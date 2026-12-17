from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
from .layering import bleed_alpha_edges, compute_global_depth_thresholds, segment_depth_layers
from .superres import DetailEnhancer, extract_high_freq_detail, generate_xuan_paper_grain

Image.MAX_IMAGE_PIXELS = None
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
    # Edge color bleeding prevents any dark halo fringes during GPU bilinear filtering
    clean_rgb = bleed_alpha_edges(rgb, alpha_f32, radius=4)
    a_u8 = np.clip(alpha_f32 * 255.0, 0, 255).astype(np.uint8)
    rgba = np.dstack([clean_rgb, a_u8])
    Image.fromarray(rgba, mode="RGBA").save(path, compress_level=3)


def _save_gray(path: Path, gray_f32: np.ndarray) -> None:
    u8 = np.clip(gray_f32 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, compress_level=3)


def _detect_layout(w: int, h: int) -> str:
    aspect = w / float(h)
    if aspect >= 2.05:
        return "wide-scroll"
    if aspect <= 0.64:
        return "tall-scroll"
    return "standard"


def _compute_zones(
    full_w: int,
    full_h: int,
    layout: str,
) -> List[Dict]:
    """
    Partition ultra-wide or ultra-tall ultra-HD paintings into overlapping streaming zones
    so the Three.js viewer loads only viewport-visible zones + streams native/SR detail on demand.
    """
    if layout == "wide-scroll":
        # Aim for ~1.45:1 aspect per zone with ~14% overlap for invisible feather blending
        target_zone_w = max(800, int(round(full_h * 1.45)))
        overlap_ratio = 0.14
        step = max(256, int(round(target_zone_w * (1.0 - overlap_ratio))))
        num_zones = max(2, min(7, int(math.ceil((full_w - target_zone_w) / float(step))) + 1))
        # Distribute evenly across full_w
        if num_zones == 1:
            xs = [(0, full_w)]
        else:
            zone_w = int(round(full_w / (1.0 + (num_zones - 1) * (1.0 - overlap_ratio))))
            zone_w = min(full_w, max(512, zone_w))
            stride = (full_w - zone_w) / float(num_zones - 1)
            xs = []
            for i in range(num_zones):
                x0 = int(round(i * stride))
                x1 = min(full_w, x0 + zone_w)
                if i == num_zones - 1:
                    x1 = full_w
                    x0 = max(0, full_w - zone_w)
                xs.append((x0, x1))

        zones = []
        for i, (x0, x1) in enumerate(xs):
            ov_left = (xs[i - 1][1] - x0) / float(x1 - x0) if i > 0 else 0.0
            ov_right = (x1 - xs[i + 1][0]) / float(x1 - x0) if i < len(xs) - 1 else 0.0
            zones.append(
                {
                    "id": f"zone_{i}",
                    "index": i,
                    "x0": x0,
                    "y0": 0,
                    "x1": x1,
                    "y1": full_h,
                    "u0": round(x0 / float(full_w), 6),
                    "u1": round(x1 / float(full_w), 6),
                    "v0": 0.0,
                    "v1": 1.0,
                    "fadeLeft": round(max(0.0, ov_left), 4),
                    "fadeRight": round(max(0.0, ov_right), 4),
                    "fadeTop": 0.0,
                    "fadeBottom": 0.0,
                }
            )
        return zones

    if layout == "tall-scroll":
        target_zone_h = max(900, int(round(full_w * 1.15)))
        overlap_ratio = 0.14
        step = max(256, int(round(target_zone_h * (1.0 - overlap_ratio))))
        num_zones = max(2, min(5, int(math.ceil((full_h - target_zone_h) / float(step))) + 1))
        zone_h = int(round(full_h / (1.0 + (num_zones - 1) * (1.0 - overlap_ratio))))
        zone_h = min(full_h, max(512, zone_h))
        stride = (full_h - zone_h) / float(max(1, num_zones - 1))
        ys = []
        for i in range(num_zones):
            y0 = int(round(i * stride))
            y1 = min(full_h, y0 + zone_h)
            if i == num_zones - 1:
                y1 = full_h
                y0 = max(0, full_h - zone_h)
            ys.append((y0, y1))

        zones = []
        for i, (y0, y1) in enumerate(ys):
            ov_top = (ys[i - 1][1] - y0) / float(y1 - y0) if i > 0 else 0.0
            ov_bot = (y1 - ys[i + 1][0]) / float(y1 - y0) if i < len(ys) - 1 else 0.0
            # Note: WebGL V=1 is top, V=0 is bottom; we store image-top vTop0..vTop1 cleanly
            zones.append(
                {
                    "id": f"zone_{i}",
                    "index": i,
                    "x0": 0,
                    "y0": y0,
                    "x1": full_w,
                    "y1": y1,
                    "u0": 0.0,
                    "u1": 1.0,
                    "v0": round(y0 / float(full_h), 6),  # top=0 -> bottom=1
                    "v1": round(y1 / float(full_h), 6),
                    "fadeLeft": 0.0,
                    "fadeRight": 0.0,
                    "fadeTop": round(max(0.0, ov_top), 4),
                    "fadeBottom": round(max(0.0, ov_bot), 4),
                }
            )
        return zones

    # Standard single-zone artwork
    return [
        {
            "id": "zone_0",
            "index": 0,
            "x0": 0,
            "y0": 0,
            "x1": full_w,
            "y1": full_h,
            "u0": 0.0,
            "u1": 1.0,
            "v0": 0.0,
            "v1": 1.0,
            "fadeLeft": 0.0,
            "fadeRight": 0.0,
            "fadeTop": 0.0,
            "fadeBottom": 0.0,
        }
    ]


def _fit_multiple8(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w, _ = rgb.shape
    longest = max(h, w)
    if longest > max_dim:
        s = max_dim / float(longest)
        nw = max(64, (int(round(w * s)) // 8) * 8)
        nh = max(64, (int(round(h * s)) // 8) * 8)
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    nw = max(64, (w // 8) * 8)
    nh = max(64, (h // 8) * 8)
    if nw != w or nh != h:
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return rgb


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
    Partitioned Ultra-HD Guofeng Scroll 3D Pipeline (v2):
      - Automatically partitions ultra-wide / ultra-tall scrolls into overlapping streaming zones
      - Runs sliding-window Depth Anything V2 + Guofeng Silk/Paper & Three-Distances optimization
      - Computes globally consistent depth thresholds across all zones
      - For each zone: Guided Alpha Matting + LaMa joint color/depth inpainting + Traditional Control B
      - Preserves native ultra-HD crop OR runs Real-ESRGAN 2x super-resolution for zoom-in streaming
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
    zones_root = out_dir / "zones"
    out_dir.mkdir(parents=True, exist_ok=True)
    zones_root.mkdir(parents=True, exist_ok=True)

    notify("load", 0.04, "读取极高清古画并分析长卷分区布局")
    pil_full = Image.open(image_path).convert("RGB")
    full_w, full_h = pil_full.size
    full_rgb = np.array(pil_full)
    layout = _detect_layout(full_w, full_h)
    zone_defs = _compute_zones(full_w, full_h, layout)

    # Save global overview (for instant minimap & rapid initial loading)
    overview_max = 2400 if layout != "standard" else 1440
    overview_rgb = _fit_multiple8(full_rgb, overview_max)
    _save_rgb(out_dir / "overview.jpg", overview_rgb, quality=90)
    # Shared seamless Xuan-paper micro-grain
    Image.fromarray(generate_xuan_paper_grain(size=512), mode="L").save(out_dir / "paper_grain.png")

    # ---- Step 1: Global Tiled Depth Estimation (at high working resolution) ----
    # Keep high detail along the long axis so every zone inherits razor-sharp depth!
    if layout == "wide-scroll":
        work_h = min(full_h, 960)
        work_w = max(64, (int(round(full_w * (work_h / float(full_h)))) // 8) * 8)
        work_h = max(64, (work_h // 8) * 8)
    elif layout == "tall-scroll":
        work_w = min(full_w, 1088)
        work_h = max(64, (int(round(full_h * (work_w / float(full_w)))) // 8) * 8)
        work_w = max(64, (work_w // 8) * 8)
    else:
        work_rgb_tmp = _fit_multiple8(full_rgb, cfg.max_size)
        work_h, work_w = work_rgb_tmp.shape[:2]

    work_rgb = cv2.resize(full_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)

    notify("depth", 0.12, f"滑窗多尺度深度估计 ({layout}, {work_w}×{work_h})")
    t0 = time.perf_counter()
    depth_est = DepthEstimator(cfg)
    raw_depth, depth_model_used = depth_est.predict(work_rgb)
    depth_est.release()
    timings["depth_estimation_s"] = round(time.perf_counter() - t0, 3)

    # ---- Step 2: Global Guofeng Depth Optimization (Silk/Paper + 三远法 + Fine Detail) ----
    notify("guofeng_opt", 0.25, "国画散点透视、中远景细节拉伸与顶部古绢锁层优化")
    t0 = time.perf_counter()
    depth_opt, blank_mask, top_sky_global = optimize_guofeng_depth(work_rgb, raw_depth, cfg, layout=layout)
    global_thresholds = compute_global_depth_thresholds(depth_opt, cfg.num_layers, top_sky_mask=top_sky_global)
    water_global = detect_water_mask(work_rgb, depth_opt)

    # Save global overview depth visualizations (for minimap & diagnostics)
    _save_gray(out_dir / "depth_overview.png", cv2.resize(depth_opt, (overview_rgb.shape[1], overview_rgb.shape[0])))
    _save_rgb(out_dir / "depth_ink_overview.jpg", render_ink_depth(cv2.resize(depth_opt, (overview_rgb.shape[1], overview_rgb.shape[0]))), quality=90)
    timings["guofeng_optimization_s"] = round(time.perf_counter() - t0, 3)

    # ---- Step 3 & 4: Per-Zone Layering + LaMa Joint Inpainting + Traditional Control B ----
    notify("zones", 0.35, f"构建 {len(zone_defs)} 个无缝重叠分区（分层 + LaMa/传统对照组 + 超清细节）")
    t_inpaint_start = time.perf_counter()
    lama = LaMaInpainter(cfg)
    lama_backend_used = "none"

    zone_manifests: List[Dict] = []
    zone_base_max = 1024 if len(zone_defs) > 1 else cfg.max_size
    zone_uhd_max = 2048  # Native ultra-HD or 2x SR cap per zone (5 zones => >10,000px total!)

    # Keep zone RGBs for optional SR pass after releasing LaMa VRAM
    pending_sr_zones: List[Tuple[int, Path, np.ndarray, np.ndarray]] = []
    inpaint_cov_list: List[float] = []

    for z_idx, zdef in enumerate(zone_defs):
        z_dir = zones_root / zdef["id"]
        z_dir.mkdir(parents=True, exist_ok=True)
        pct = 0.35 + 0.45 * (z_idx / max(len(zone_defs), 1))
        notify("zones", pct, f"处理分区 {z_idx + 1}/{len(zone_defs)}（分层抠图 + LaMa 联合补全）")

        x0, y0, x1, y1 = zdef["x0"], zdef["y0"], zdef["x1"], zdef["y1"]
        native_crop = full_rgb[y0:y1, x0:x1]
        base_rgb = _fit_multiple8(native_crop, zone_base_max)
        bh, bw = base_rgb.shape[:2]

        # Crop matching slice from globally aligned depth & water mask
        wx0 = int(round(zdef["u0"] * work_w))
        wx1 = max(wx0 + 8, int(round(zdef["u1"] * work_w)))
        wy0 = int(round(zdef["v0"] * work_h))
        wy1 = max(wy0 + 8, int(round(zdef["v1"] * work_h)))
        z_depth = cv2.resize(depth_opt[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_water = cv2.resize(water_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_top_sky = cv2.resize(top_sky_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_NEAREST)

        # Auxiliary maps per zone
        z_normal = compute_normal_map(z_depth, strength=cfg.normal_strength)
        z_depth_ink = render_ink_depth(z_depth)
        z_depth_color = render_colormap_depth(z_depth)

        _save_rgb(z_dir / "original.jpg", base_rgb, quality=92)
        _save_gray(z_dir / "depth.png", z_depth)
        _save_rgb(z_dir / "depth_ink.jpg", z_depth_ink, quality=90)
        _save_rgb(z_dir / "depth_color.jpg", z_depth_color, quality=90)
        _save_rgb(z_dir / "normal.png", z_normal)
        _save_gray(z_dir / "water_mask.png", z_water)

        # Layer segmentation using GLOBAL thresholds + Edge-Snapped Matting + Top-Sky Lock
        layers, _, _ = segment_depth_layers(
            z_depth,
            cfg,
            rgb_guide=base_rgb,
            fixed_thresholds=global_thresholds,
            top_sky_mask=z_top_sky,
        )

        layer_entries = []
        combined_synth = np.zeros((bh, bw), dtype=np.float32)

        for l_idx, layer in enumerate(layers):
            ours_rgb, ours_depth, backend_name = lama.inpaint_layer(
                rgb=base_rgb,
                layer_depth=layer.layer_depth,
                visible_mask=layer.visible_mask,
                inpaint_mask=layer.inpaint_mask,
                depth_min=layer.depth_min,
                depth_max=layer.depth_max,
            )
            if backend_name != "none":
                lama_backend_used = backend_name

            trad_rgb = (
                traditional_inpaint_color(base_rgb, layer.visible_mask, layer.inpaint_mask)
                if cfg.generate_traditional_control
                else ours_rgb
            )

            ours_file = f"layer_{l_idx}_ours.png"
            trad_file = f"layer_{l_idx}_trad.png"
            depth_file = f"layer_{l_idx}_depth.png"
            synth_file = f"layer_{l_idx}_synth_mask.png"

            _save_rgba(z_dir / ours_file, ours_rgb, layer.render_alpha)
            _save_rgba(z_dir / trad_file, trad_rgb, layer.render_alpha)
            _save_gray(z_dir / depth_file, ours_depth)
            # Pack 3 masks into RGB synth_mask (ZERO extra textures/requests!):
            #   R = LaMa synthesized mask | G = crisp Exploded-View visible silhouette | B = contour rim
            packed_mask = np.stack(
                [
                    np.clip(layer.synthesized_mask * 255.0, 0, 255),
                    np.clip(layer.crisp_visible * 255.0, 0, 255),
                    np.clip(layer.silhouette_rim * 255.0, 0, 255),
                ],
                axis=-1,
            ).astype(np.uint8)
            _save_rgb(z_dir / synth_file, packed_mask)

            combined_synth = np.maximum(combined_synth, layer.synthesized_mask)
            layer_entries.append(
                {
                    "index": l_idx,
                    "name": _layer_label(l_idx, len(layers)),
                    "depthMin": round(layer.depth_min, 4),
                    "depthMax": round(layer.depth_max, 4),
                    "depthMean": round(layer.depth_mean, 4),
                    "inpaintedRatio": round(float(layer.inpaint_mask.mean()), 4),
                    "oursTexture": ours_file,
                    "tradTexture": trad_file,
                    "depthTexture": depth_file,
                    "synthMask": synth_file,
                }
            )

        _save_gray(z_dir / "inpaint_mask_all.png", combined_synth)
        inpaint_cov_list.append(float(combined_synth.mean()))

        pending_sr_zones.append((z_idx, z_dir, base_rgb, native_crop))
        zone_manifests.append(
            {
                "id": zdef["id"],
                "index": z_idx,
                "u0": zdef["u0"],
                "u1": zdef["u1"],
                "v0": zdef["v0"],
                "v1": zdef["v1"],
                "fadeLeft": zdef["fadeLeft"],
                "fadeRight": zdef["fadeRight"],
                "fadeTop": zdef["fadeTop"],
                "fadeBottom": zdef["fadeBottom"],
                "baseWidth": bw,
                "baseHeight": bh,
                "nativeWidth": native_crop.shape[1],
                "nativeHeight": native_crop.shape[0],
                "uhdWidth": bw * 2,
                "uhdHeight": bh * 2,
                "assets": {
                    "original": "original.jpg",
                    "originalSr": "uhd_detail.jpg",
                    "detailHf": "detail_hf.png",
                    "depth": "depth.png",
                    "depthInk": "depth_ink.jpg",
                    "depthColor": "depth_color.jpg",
                    "normal": "normal.png",
                    "waterMask": "water_mask.png",
                    "inpaintMaskAll": "inpaint_mask_all.png",
                },
                "layers": layer_entries,
            }
        )

    lama.release()
    timings["inpainting_and_layering_s"] = round(time.perf_counter() - t_inpaint_start, 3)

    # ---- Step 5: Ultra-HD Detail Texture & High-Frequency Brushstroke Map per Zone ----
    notify("superres", 0.84, "生成各分区超清细节贴图（原生极高清 / Real-ESRGAN 超分）")
    t_sr = time.perf_counter()
    enhancer = DetailEnhancer(cfg)
    sr_backend_used = "native-uhd"

    for z_idx, z_dir, base_rgb, native_crop in pending_sr_zones:
        bh, bw = base_rgb.shape[:2]
        nh, nw = native_crop.shape[:2]
        # If the native scan is already >= 1.45x higher res than base_rgb, preserve authentic
        # museum ultra-HD scan pixels + subtle ink crispness; otherwise run Real-ESRGAN 2x!
        if max(nh, nw) >= int(max(bh, bw) * 1.45):
            uhd_rgb = _fit_multiple8(native_crop, zone_uhd_max)
            # Gentle luminance edge micro-sharpening preserving authentic brushwork
            lab = cv2.cvtColor(uhd_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            l_blur = cv2.GaussianBlur(lab[..., 0], (0, 0), sigmaX=1.0)
            lab[..., 0] = np.clip(lab[..., 0] + 0.25 * (lab[..., 0] - l_blur), 0, 255)
            uhd_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
            sr_backend_used = "native-uhd+ink-detail"
        else:
            uhd_rgb, sr_backend_used = enhancer.enhance(base_rgb, scale=cfg.superres_scale)
            if max(uhd_rgb.shape[:2]) > zone_uhd_max:
                uhd_rgb = _fit_multiple8(uhd_rgb, zone_uhd_max)

        hf_detail = extract_high_freq_detail(uhd_rgb, base_rgb)
        _save_rgb(z_dir / "uhd_detail.jpg", uhd_rgb, quality=93)
        _save_rgb(z_dir / "detail_hf.png", hf_detail)
        zone_manifests[z_idx]["uhdWidth"] = uhd_rgb.shape[1]
        zone_manifests[z_idx]["uhdHeight"] = uhd_rgb.shape[0]

    enhancer.release()
    timings["superres_s"] = round(time.perf_counter() - t_sr, 3)

    total_s = round(time.perf_counter() - t_total_start, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    timings["total_s"] = total_s

    manifest = {
        "version": 2,
        "id": scene_id,
        "title": title or scene_id,
        "subtitle": subtitle or "极高清山水画立体场景",
        "style": style,
        "layout": layout,
        "width": full_w,
        "height": full_h,
        "aspect": round(full_w / float(full_h), 5),
        "numLayers": cfg.num_layers,
        "thresholds": [round(t, 4) for t in global_thresholds],
        "overview": {
            "image": "overview.jpg",
            "depth": "depth_overview.png",
            "depthInk": "depth_ink_overview.jpg",
            "paperGrain": "paper_grain.png",
            "width": overview_rgb.shape[1],
            "height": overview_rgb.shape[0],
        },
        "zones": zone_manifests,
        "models": {
            "depth": depth_model_used,
            "inpaint": lama_backend_used,
            "superres": sr_backend_used,
            "device": cfg.device,
        },
        "metrics": {
            "timings": timings,
            "peakVramMB": peak_vram_mb,
            "zoneCount": len(zone_manifests),
            "totalInpaintedCoverage": round(float(np.mean(inpaint_cov_list)), 4),
            "dilationPx": cfg.dilation_px,
        },
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    notify(
        "done",
        1.0,
        f"分区预处理完成（{len(zone_manifests)} 分区，总耗时 {total_s:.1f}s，峰值显存 {peak_vram_mb:.0f} MB）",
    )
    return manifest


def _layer_label(idx: int, total: int) -> str:
    names_5 = [
        "空绢远天（背景层）",
        "远山烟波（远景层）",
        "中远重峦村落（中远层）",
        "中景主峰崖亭（中前层）",
        "近景松石长桥（前景层）",
    ]
    if total == 5:
        return names_5[idx]
    names_4 = ["远山云霭（背景层）", "中远重峦（中后层）", "中景峰亭（中前层）", "近景松石（前景层）"]
    if total == 4:
        return names_4[idx]
    return f"深度层 {idx + 1}"


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run Guofeng Scroll 3D v2 Partitioned Pipeline.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--subtitle", default=None)
    parser.add_argument("--style", default="blue-green", choices=["blue-green", "ink-wash"])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dilation", type=int, default=64)
    args = parser.parse_args()

    cfg = PipelineConfig(num_layers=args.layers, dilation_px=args.dilation)
    run_pipeline(
        image_path=args.image,
        scene_id=args.id,
        title=args.title,
        subtitle=args.subtitle,
        style=args.style,
        config=cfg,
    )
