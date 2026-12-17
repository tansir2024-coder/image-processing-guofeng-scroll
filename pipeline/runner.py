from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import numpy as np
from PIL import Image
import torch

from .config import PipelineConfig, SCENES_DIR
from .depth_estimator import (
    DepthEstimator,
    compute_normal_map,
    detect_water_mask,
    optimize_guofeng_depth,
    render_colormap_depth,
    render_ink_depth,
)
from .inpainting import LaMaInpainter, traditional_inpaint_color
from .layering import segment_depth_layers
from .superres import DetailEnhancer, extract_high_freq_detail, generate_xuan_paper_grain

logger = logging.getLogger(__name__)


ProgressCallback = Callable[[str, float, str], None]


def _save_rgb(path: Path, rgb: np.ndarray, quality: int = 92) -> None:
    img = Image.fromarray(rgb)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        img.save(path, quality=quality, subsampling=0)
    elif path.suffix.lower() == ".webp":
        img.save(path, quality=quality, method=4)
    else:
        img.save(path)


def _save_rgba(path: Path, rgb: np.ndarray, alpha_f32: np.ndarray) -> None:
    a_u8 = np.clip(alpha_f32 * 255.0, 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb, a_u8])
    Image.fromarray(rgba, mode="RGBA").save(path, compress_level=3)


def _save_gray(path: Path, gray_f32: np.ndarray) -> None:
    u8 = np.clip(gray_f32 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, compress_level=3)


def _resize_to_max(rgb: np.ndarray, max_size: int) -> np.ndarray:
    h, w, _ = rgb.shape
    longest = max(h, w)
    if longest <= max_size:
        # Ensure dimensions are multiples of 8 for clean LaMa / shader alignment
        nh = (h // 8) * 8
        nw = (w // 8) * 8
        if nh != h or nw != w:
            return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        return rgb
    scale = max_size / float(longest)
    nw = max(64, (int(round(w * scale)) // 8) * 8)
    nh = max(64, (int(round(h * scale)) // 8) * 8)
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def run_pipeline(
    image_path: str | Path,
    scene_id: str,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    style: str = "blue-green",
    output_root: Path = SCENES_DIR,
    config: Optional[PipelineConfig] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict:
    """
    Execute the complete Guofeng Scroll 3D preprocessing pipeline:
      1. Load & normalize artwork
      2. Monocular Depth Estimation (Depth Anything V2)
      3. Guofeng Depth Prior Optimization (Guided Filter + Blank Space + Water + Normal Map)
      4. Multi-Layer Continuous Curved Surface Splitting (with large-angle safety dilation)
      5. Joint Color + Depth Inpainting (Ours: LaMa, Control B: Traditional OpenCV)
      6. Super-Resolution + High-Frequency Ink Detail + Xuan Paper Grain
      7. Export standardized scene asset pack + manifest.json
    """
    cfg = config or PipelineConfig()
    t_total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def notify(stage: str, pct: float, msg: str) -> None:
        logger.info("[%3.0f%%] %s: %s", pct * 100, stage, msg)
        if progress_cb:
            progress_cb(stage, pct, msg)

    out_dir = Path(output_root) / scene_id
    out_dir.mkdir(parents=True, exist_ok=True)

    notify("load", 0.05, "读取古画并归一化尺寸")
    pil_orig = Image.open(image_path).convert("RGB")
    orig_w, orig_h = pil_orig.size
    rgb = _resize_to_max(np.array(pil_orig), cfg.max_size)
    h, w, _ = rgb.shape

    _save_rgb(out_dir / "original.jpg", rgb, quality=94)

    # ---- Step 1: Depth Estimation ----
    notify("depth", 0.15, f"单目深度估计 ({cfg.depth_model_id})")
    t0 = time.perf_counter()
    depth_est = DepthEstimator(cfg)
    raw_depth, depth_model_used = depth_est.predict(rgb)
    depth_est.release()
    timings["depth_estimation_s"] = round(time.perf_counter() - t0, 3)

    # Save raw unoptimized depth for ablation inspection
    p_lo, p_hi = np.percentile(raw_depth, [1.0, 99.0])
    raw_norm = np.clip((raw_depth - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    _save_gray(out_dir / "depth_raw.png", raw_norm)

    # ---- Step 2: Guofeng Depth Optimization & Auxiliary Maps ----
    notify("guofeng_opt", 0.30, "国画深度先验优化（引导滤波 / 留白矫正 / 水面与法线）")
    t0 = time.perf_counter()
    depth_opt, blank_mask = optimize_guofeng_depth(rgb, raw_depth, cfg)
    normal_rgb = compute_normal_map(depth_opt, strength=cfg.normal_strength)
    water_mask = detect_water_mask(rgb, depth_opt)
    ink_depth_rgb = render_ink_depth(depth_opt)
    color_depth_rgb = render_colormap_depth(depth_opt)

    _save_gray(out_dir / "depth.png", depth_opt)
    _save_gray(out_dir / "blank_mask.png", blank_mask)
    _save_gray(out_dir / "water_mask.png", water_mask)
    _save_rgb(out_dir / "normal.png", normal_rgb)
    _save_rgb(out_dir / "depth_ink.jpg", ink_depth_rgb, quality=92)
    _save_rgb(out_dir / "depth_color.jpg", color_depth_rgb, quality=92)
    timings["guofeng_optimization_s"] = round(time.perf_counter() - t0, 3)

    # ---- Step 3: Multi-Layer Continuous Surface Splitting ----
    notify("layering", 0.42, f"深度突变边缘切分 {cfg.num_layers} 层连续曲面（外扩 {cfg.dilation_px}px）")
    t0 = time.perf_counter()
    layers, thresholds, _ = segment_depth_layers(depth_opt, cfg)
    timings["layering_s"] = round(time.perf_counter() - t0, 3)

    # ---- Step 4: Joint Color + Depth Inpainting (Ours: LaMa + Control B: Traditional) ----
    notify("inpainting", 0.55, "遮挡区域识别与联合补全（LaMa + 传统方法对照组）")
    t0 = time.perf_counter()
    lama = LaMaInpainter(cfg)
    lama_backend_used = "none"

    layer_entries = []
    combined_inpaint_mask = np.zeros((h, w), dtype=np.float32)

    for idx, layer in enumerate(layers):
        pct = 0.55 + 0.25 * (idx / max(len(layers), 1))
        notify("inpainting", pct, f"补全第 {idx + 1}/{len(layers)} 层遮挡色彩与深度")

        # Ours: LaMa joint color + depth inpainting
        ours_rgb, ours_depth, backend_name = lama.inpaint_layer(
            rgb=rgb,
            layer_depth=layer.layer_depth,
            visible_mask=layer.visible_mask,
            inpaint_mask=layer.inpaint_mask,
            depth_min=layer.depth_min,
            depth_max=layer.depth_max,
        )
        if backend_name != "none":
            lama_backend_used = backend_name

        # Control B: Traditional OpenCV Telea/NS inpainting on the exact same mask
        trad_rgb = (
            traditional_inpaint_color(rgb, layer.visible_mask, layer.inpaint_mask)
            if cfg.generate_traditional_control
            else ours_rgb
        )

        # Save layer assets
        ours_rgba_file = f"layer_{idx}_ours.png"
        trad_rgba_file = f"layer_{idx}_trad.png"
        depth_file = f"layer_{idx}_depth.png"
        synth_file = f"layer_{idx}_synth_mask.png"

        _save_rgba(out_dir / ours_rgba_file, ours_rgb, layer.render_alpha)
        _save_rgba(out_dir / trad_rgba_file, trad_rgb, layer.render_alpha)
        _save_gray(out_dir / depth_file, ours_depth)
        _save_gray(out_dir / synth_file, layer.synthesized_mask)

        combined_inpaint_mask = np.maximum(combined_inpaint_mask, layer.synthesized_mask)

        layer_entries.append(
            {
                "index": idx,
                "name": _layer_label(idx, len(layers)),
                "depthMin": round(layer.depth_min, 4),
                "depthMax": round(layer.depth_max, 4),
                "depthMean": round(layer.depth_mean, 4),
                "inpaintedRatio": round(float(layer.inpaint_mask.mean()), 4),
                "oursTexture": ours_rgba_file,
                "tradTexture": trad_rgba_file,
                "depthTexture": depth_file,
                "synthMask": synth_file,
            }
        )

    lama.release()
    _save_gray(out_dir / "inpaint_mask_all.png", combined_inpaint_mask)
    timings["inpainting_s"] = round(time.perf_counter() - t0, 3)

    # ---- Step 5: Super-Resolution & Dynamic Zoom Detail Maps ----
    notify("superres", 0.85, f"画质超分与笔墨高频细节提取 ({cfg.superres_scale}x)")
    t0 = time.perf_counter()
    enhancer = DetailEnhancer(cfg)
    sr_rgb, sr_backend_used = enhancer.enhance(rgb, scale=cfg.superres_scale)
    enhancer.release()

    hf_detail = extract_high_freq_detail(sr_rgb, rgb)
    paper_grain = generate_xuan_paper_grain(size=512)

    _save_rgb(out_dir / "original_sr.jpg", sr_rgb, quality=93)
    _save_rgb(out_dir / "detail_hf.png", hf_detail)
    Image.fromarray(paper_grain, mode="L").save(out_dir / "paper_grain.png")
    timings["superres_s"] = round(time.perf_counter() - t0, 3)

    total_s = round(time.perf_counter() - t_total_start, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    timings["total_s"] = total_s

    manifest = {
        "id": scene_id,
        "title": title or scene_id,
        "subtitle": subtitle or "山水局部立体场景",
        "style": style,
        "width": w,
        "height": h,
        "aspect": round(w / float(h), 5),
        "originalWidth": orig_w,
        "originalHeight": orig_h,
        "srWidth": sr_rgb.shape[1],
        "srHeight": sr_rgb.shape[0],
        "assets": {
            "original": "original.jpg",
            "originalSr": "original_sr.jpg",
            "detailHf": "detail_hf.png",
            "paperGrain": "paper_grain.png",
            "depth": "depth.png",
            "depthRaw": "depth_raw.png",
            "depthInk": "depth_ink.jpg",
            "depthColor": "depth_color.jpg",
            "normal": "normal.png",
            "waterMask": "water_mask.png",
            "blankMask": "blank_mask.png",
            "inpaintMaskAll": "inpaint_mask_all.png",
        },
        "layers": layer_entries,
        "thresholds": [round(t, 4) for t in thresholds],
        "models": {
            "depth": depth_model_used,
            "inpaint": lama_backend_used,
            "superres": sr_backend_used,
            "device": cfg.device,
        },
        "metrics": {
            "timings": timings,
            "peakVramMB": peak_vram_mb,
            "totalInpaintedCoverage": round(float(combined_inpaint_mask.mean()), 4),
            "dilationPx": cfg.dilation_px,
        },
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    notify("done", 1.0, f"预处理完成（总耗时 {total_s:.2f}s，峰值显存 {peak_vram_mb:.0f} MB）")
    return manifest


def _layer_label(idx: int, total: int) -> str:
    names_4 = ["远山云霭（背景层）", "中远重峦（中后层）", "中景峰亭（中前层）", "近景松石（前景层）"]
    if total == 4:
        return names_4[idx]
    return f"深度层 {idx + 1}"


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run Guofeng Scroll 3D preprocessing pipeline.")
    parser.add_argument("--image", required=True, help="Path to input painting image.")
    parser.add_argument("--id", required=True, help="Scene ID (output folder name).")
    parser.add_argument("--title", default=None, help="Display title.")
    parser.add_argument("--subtitle", default=None, help="Display subtitle.")
    parser.add_argument("--style", default="blue-green", choices=["blue-green", "ink-wash"])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dilation", type=int, default=64)
    parser.add_argument("--max-size", type=int, default=1280)
    parser.add_argument("--no-lama", action="store_true")
    parser.add_argument("--no-sr", action="store_true")
    args = parser.parse_args()

    cfg = PipelineConfig(
        num_layers=args.layers,
        dilation_px=args.dilation,
        max_size=args.max_size,
        use_lama=not args.no_lama,
        use_superres=not args.no_sr,
    )
    run_pipeline(
        image_path=args.image,
        scene_id=args.id,
        title=args.title,
        subtitle=args.subtitle,
        style=args.style,
        config=cfg,
    )
