"""
Guofeng Scroll 3D v5 — Lean, Core-Focused Adaptive Spatial Layering Pipeline
============================================================================
Zero bloat — every single stage directly solves a core visual/geometric challenge:

  1. Core Semantic-Guided Coarse Depth:
       Depth-Anything-V2-Large PatchFusion + Fine-tuned CLPD SegFormer-B5 (14 classes)
       + Teammate `guhua-stereo-viewer` VoidPrior & SLIC Contact-Point Ordering
  2. Adaptive Sharp Layering (Auto-K: 4..8 layers):
       1D GMM-BIC optimal layer count + atomic CLPD object cohesion (whole trees/pavilions/
       bridges/boats stay intact!) + 1px ink-snapped silhouettes + ±24° angle-bounded
       narrow visibility rings
  3. Angle-Bounded Generative High-Freq Band Inpainting + Local Generative Texture Refinement:
       LaMa structural continuation -> SD 1.5 FP16 masked narrow-band high-freq synthesis
       + Lab tone & brushwork variance match; plus tiled SD 1.5 local high-frequency detail
       injection baked into each zone's UHD streaming texture during preprocessing!
  4. Per-Layer Independent Depth Estimation + Global Affine Depth Stitching:
       Runs Depth-Anything-V2-Large independently per painted layer (100% dynamic range per
       layer!), then affinely maps into non-overlapping global depth slots + smooth continuous
       CLPD water slope!
"""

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

from .adaptive_layering import (
    build_cohesive_global_label_map,
    estimate_adaptive_layer_count,
    segment_adaptive_sharp_layers,
)
from .config import PipelineConfig, SCENES_DIR
from .depth_methods import (
    PRESET_RECIPES,
    compose_depth_pipeline,
    compute_normal_map,
    detect_silk_or_paper_mask,
    detect_water_mask,
    estimate_depth_da3,
    estimate_depth_marigold,
    estimate_depth_vit_patchfusion,
    fuse_base_depths,
    predict_clpd_semantics,
    refine_depth_scribbles,
    render_clpd_semantic_map,
    render_colormap_depth,
    render_ink_depth,
    segment_slic_ink_regions,
)
from .generative_inpaint import GenerativeBandInpainter
from .inpainting import LaMaInpainter, traditional_inpaint_color
from .layering import bleed_alpha_edges
from .per_layer_depth import estimate_and_stitch_per_layer_depths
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
    clean_rgb = bleed_alpha_edges(rgb, alpha_f32, radius=4)
    a_u8 = np.clip(alpha_f32 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([clean_rgb, a_u8]), mode="RGBA").save(path, compress_level=3)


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


def _compute_zones(full_w: int, full_h: int, layout: str) -> List[Dict]:
    if layout == "wide-scroll":
        target_zone_w = max(800, int(round(full_h * 1.45)))
        overlap_ratio = 0.14
        step = max(256, int(round(target_zone_w * (1.0 - overlap_ratio))))
        num_zones = max(2, min(7, int(math.ceil((full_w - target_zone_w) / float(step))) + 1))
        if num_zones == 1:
            xs = [(0, full_w)]
        else:
            zone_w = min(full_w, max(512, int(round(full_w / (1.0 + (num_zones - 1) * (1.0 - overlap_ratio))))))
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
        zone_h = min(full_h, max(512, int(round(full_h / (1.0 + (num_zones - 1) * (1.0 - overlap_ratio))))))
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
                    "v0": round(y0 / float(full_h), 6),
                    "v1": round(y1 / float(full_h), 6),
                    "fadeLeft": 0.0,
                    "fadeRight": 0.0,
                    "fadeTop": round(max(0.0, ov_top), 4),
                    "fadeBottom": round(max(0.0, ov_bot), 4),
                }
            )
        return zones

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


def _layer_label(idx: int, total: int) -> str:
    if idx == 0:
        return "空绢远天（背景层）"
    if idx == total - 1:
        return f"近景主石松亭（第 {idx + 1}/{total} 前景层）"
    frac = idx / float(max(total - 1, 1))
    if frac < 0.35:
        return f"远山烟波（第 {idx + 1}/{total} 远景层）"
    if frac < 0.68:
        return f"中远重峦聚落（第 {idx + 1}/{total} 中景层）"
    return f"中前峰崖林木（第 {idx + 1}/{total} 中前层）"


def run_pipeline(
    image_path: str | Path,
    scene_id: str,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    style: str = "blue-green",
    output_root: Path = SCENES_DIR,
    config: Optional[PipelineConfig] = None,
    adaptive_layers: bool = True,
    enabled_modifiers: Optional[List[str]] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict:
    """
    Guofeng Scroll 3D v5 Core Pipeline:
      1. Coarse Semantic Depth: DAV2-Large PatchFusion + CLPD SegFormer-B5 + Teammate Priors
      2. Adaptive Sharp Layering (Auto-K 4..8 layers, atomic semantic objects, 1px crisp edges)
      3. Angle-Bounded Generative Band Inpainting (LaMa + SD 1.5 narrow-band HF synthesis)
      4. Per-Layer Independent Depth Estimation + Global Affine Depth Stitching
      5. Preprocessing Local Generative Texture Refinement (UHD + SD 1.5 local HF ink detail)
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

    overview_max = 2400 if layout != "standard" else 1440
    overview_rgb = _fit_multiple8(full_rgb, overview_max)
    _save_rgb(out_dir / "overview.jpg", overview_rgb, quality=90)
    Image.fromarray(generate_xuan_paper_grain(size=512), mode="L").save(out_dir / "paper_grain.png")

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

    # ---- Stage 1: v7 Painting-Grade Dual Depth (DA3MONO-Large + Marigold v1.1 + CLPD-B5) ----
    has_da3 = (cfg.models_dir / "da3mono-large" / "model.safetensors").exists()
    has_marigold = (cfg.models_dir / "marigold-depth-v1-1" / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()

    if has_da3:
        notify("depth_da3", 0.08, "阶段1 · DA3MONO-Large 全局宏大纵深估计")
        res_macro = estimate_depth_da3(work_rgb, cfg, layout=layout)
        timings["da3_depth_s"] = res_macro.elapsed_s
    else:
        notify("depth_vit", 0.08, "阶段1 · DAV2-Large 双尺度全局深度估计")
        res_macro = estimate_depth_vit_patchfusion(work_rgb, cfg, layout=layout)
        timings["vit_depth_s"] = res_macro.elapsed_s

    if has_marigold:
        notify("depth_marigold", 0.16, "阶段1 · Marigold v1.1 扩散深度（重峦远景微层次拆解）")
        res_mari = estimate_depth_marigold(
            work_rgb,
            cfg,
            layout=layout,
            global_anchor=res_macro.depth,
            num_steps=4,
            ensemble_size=3,
            processing_res=768,
        )
        timings["marigold_depth_s"] = res_mari.elapsed_s
        # Empirically validated v7 Multi-Frequency Fusion:
        # 62% DA3MONO-Large (-log) [razor-sharp mountain crests & pines] +
        # 38% Marigold v1.1 [deep painting-domain valley & far-peak recession]
        base_depth_fused, _ = fuse_base_depths(
            {"m1_vit": res_macro.depth, "m2_depthpro": res_mari.depth},
            {"m1_vit": 0.62, "m2_depthpro": 0.38},
            work_rgb,
        )
        depth_backbone_tag = f"{res_mari.model_name} + {res_macro.model_name}"
    else:
        base_depth_fused = res_macro.depth
        depth_backbone_tag = res_macro.model_name

    notify("clpd_sem", 0.24, "阶段1 · 故宫 CLPD 14类山水语义解析 (微调 SegFormer-B5)")
    sem_global, clpd_meta = predict_clpd_semantics(work_rgb, cfg)
    timings["clpd_semantic_s"] = clpd_meta["elapsed_s"]

    t_slic = time.perf_counter()
    slic_global = segment_slic_ink_regions(work_rgb, max_side=512, max_layers=14)
    timings["teammate_slic_s"] = round(time.perf_counter() - t_slic, 3)

    default_preset = PRESET_RECIPES["optimal_fusion"]
    active_mods = list(enabled_modifiers) if enabled_modifiers is not None else list(default_preset["modifiers"])
    depth_coarse, compose_meta = compose_depth_pipeline(
        base_depths={"m1_vit": base_depth_fused},
        rgb=work_rgb,
        weights={"m1_vit": 1.0},
        enabled_modifiers=active_mods,
        sem_map=sem_global,
        slic_labels=slic_global,
        params={"layout": layout, "framing": "pingyuan" if layout == "wide-scroll" else "gaoyuan"},
    )
    timings["compose_s"] = round(compose_meta["elapsed_ms"] / 1000.0, 3)

    _, top_sky_silk = detect_silk_or_paper_mask(work_rgb)
    # Protect CLPD mountains/trees/buildings/bridges/rocks from being swallowed by silk-color sky mask!
    solid_clpd = np.isin(sem_global, [2, 3, 5, 8, 9, 11, 12, 13])
    top_sky_silk = np.where(solid_clpd, 0, top_sky_silk).astype(np.uint8)
    # Lock CLPD sky + top-connected clouds/haze cleanly to Layer 0!
    sky_cloud_u8 = ((top_sky_silk > 0) | (sem_global == 10) | (sem_global == 4)).astype(np.uint8)
    _, sc_cc = cv2.connectedComponents(sky_cloud_u8, connectivity=8)
    top_sc_ids = set(np.unique(sc_cc[0, :]).tolist()) - {0}
    top_sky_global = np.clip(
        top_sky_silk | ((sem_global == 10).astype(np.uint8)) | (np.isin(sc_cc, list(top_sc_ids)).astype(np.uint8) if top_sc_ids else 0),
        0,
        1,
    )
    water_global = np.maximum(
        detect_water_mask(work_rgb, depth_coarse),
        cv2.GaussianBlur((sem_global == 1).astype(np.float32), (0, 0), 3.0) * 0.85,
    ).astype(np.float32)

    # ---- Stage 2: Adaptive Sculptural Layer Count K (3..5 cohesive strata via 1D GMM-BIC) ----
    notify("adaptive_k", 0.30, "阶段2 · 自适应立体分层 (K=3~5) 与全局防撕裂实体切分")
    if adaptive_layers:
        num_layers, global_thresholds, adapt_meta = estimate_adaptive_layer_count(
            depth_coarse,
            top_sky_mask=top_sky_global,
            sem_map=sem_global,
            layout=layout,
            min_layers=3,
            max_layers=5,
        )
    else:
        num_layers = max(3, min(6, cfg.num_layers))
        _, global_thresholds, adapt_meta = estimate_adaptive_layer_count(
            depth_coarse,
            top_sky_mask=top_sky_global,
            sem_map=sem_global,
            layout=layout,
            min_layers=num_layers,
            max_layers=num_layers,
        )

    # Build ONE globally consistent solid label map across the full scroll -> ZERO multi-zone seams!
    global_label_map = build_cohesive_global_label_map(
        depth=depth_coarse,
        rgb=work_rgb,
        thresholds=global_thresholds,
        num_layers=num_layers,
        top_sky_mask=top_sky_global,
        sem_map=sem_global,
        slic_labels=slic_global,
    )

    ov_size = (overview_rgb.shape[1], overview_rgb.shape[0])
    _save_gray(out_dir / "depth_overview.png", cv2.resize(depth_coarse, ov_size))
    _save_rgb(out_dir / "depth_ink_overview.jpg", render_ink_depth(cv2.resize(depth_coarse, ov_size)), quality=90)
    _save_rgb(out_dir / "depth_m1_overview.jpg", render_ink_depth(cv2.resize(base_depth_fused, ov_size)), quality=90)
    _save_rgb(
        out_dir / "clpd_sem_overview.jpg",
        render_clpd_semantic_map(cv2.resize(sem_global, ov_size, interpolation=cv2.INTER_NEAREST), overview_rgb),
        quality=90,
    )

    # ---- Stage 3a: Per-Zone Sharp Layering + LaMa Structural Base ----
    notify("zones_lama", 0.36, f"阶段3 · 自适应 K={num_layers} 层锐利切分 + LaMa 结构补全（{len(zone_defs)} 分区）")
    t_inpaint_start = time.perf_counter()
    lama = LaMaInpainter(cfg)
    lama_backend_used = "none"

    zone_base_max = 1024 if len(zone_defs) > 1 else cfg.max_size
    zone_uhd_max = 1920
    zone_records: List[Dict] = []

    for z_idx, zdef in enumerate(zone_defs):
        z_dir = zones_root / zdef["id"]
        z_dir.mkdir(parents=True, exist_ok=True)
        pct = 0.36 + 0.16 * (z_idx / max(len(zone_defs), 1))
        notify("zones_lama", pct, f"分区 {z_idx + 1}/{len(zone_defs)} · 自适应 {num_layers} 层切分 + LaMa 补全")

        x0, y0, x1, y1 = zdef["x0"], zdef["y0"], zdef["x1"], zdef["y1"]
        native_crop = full_rgb[y0:y1, x0:x1]
        base_rgb = _fit_multiple8(native_crop, zone_base_max)
        bh, bw = base_rgb.shape[:2]

        wx0 = int(round(zdef["u0"] * work_w))
        wx1 = max(wx0 + 8, int(round(zdef["u1"] * work_w)))
        wy0 = int(round(zdef["v0"] * work_h))
        wy1 = max(wy0 + 8, int(round(zdef["v1"] * work_h)))

        z_depth_coarse = cv2.resize(depth_coarse[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_vit = cv2.resize(base_depth_fused[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_sem = cv2.resize(sem_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_NEAREST)
        z_slic = cv2.resize(slic_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_NEAREST)
        z_water = cv2.resize(water_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_top_sky = cv2.resize(top_sky_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_NEAREST)
        z_label_global = cv2.resize(
            global_label_map[wy0:wy1, wx0:wx1].astype(np.int32), (bw, bh), interpolation=cv2.INTER_NEAREST
        )

        _save_rgb(z_dir / "original.jpg", base_rgb, quality=92)
        _save_gray(z_dir / "depth_m1.png", z_vit)
        _save_gray(z_dir / "depth_global.png", z_depth_coarse)
        Image.fromarray(z_sem.astype(np.uint8), mode="L").save(z_dir / "clpd_sem.png", compress_level=3)
        _save_rgb(z_dir / "clpd_sem_vis.jpg", render_clpd_semantic_map(z_sem, base_rgb), quality=90)
        Image.fromarray(z_slic.astype(np.uint8), mode="L").save(z_dir / "slic_labels.png", compress_level=3)
        _save_gray(z_dir / "water_mask.png", z_water)

        layers, _ = segment_adaptive_sharp_layers(
            depth=z_depth_coarse,
            rgb=base_rgb,
            config=cfg,
            thresholds=global_thresholds,
            num_layers=num_layers,
            top_sky_mask=z_top_sky,
            sem_map=z_sem,
            slic_labels=z_slic,
            precomputed_label_map=z_label_global,
            max_angle_deg=24.0,
        )

        lama_rgbs: List[np.ndarray] = []
        trad_rgbs: List[np.ndarray] = []
        for layer in layers:
            if layer.index == 0:
                # Layer 0 uses v7 Smart Ancient-Silk Backdrop + SDXL-Inpainting (avoids LaMa 67% checkerboard mush!)
                ours_rgb = base_rgb.copy()
                trad_rgb = (
                    traditional_inpaint_color(base_rgb, layer.visible_mask, layer.inpaint_mask)
                    if cfg.generate_traditional_control
                    else ours_rgb
                )
            else:
                ours_rgb, _, backend_name = lama.inpaint_layer(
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
            lama_rgbs.append(ours_rgb)
            trad_rgbs.append(trad_rgb)

        zone_records.append(
            {
                "z_idx": z_idx,
                "zdef": zdef,
                "z_dir": z_dir,
                "base_rgb": base_rgb,
                "native_crop": native_crop,
                "z_depth_coarse": z_depth_coarse,
                "z_sem": z_sem,
                "layers": layers,
                "lama_rgbs": lama_rgbs,
                "trad_rgbs": trad_rgbs,
            }
        )

    lama.release()

    # ---- Stage 3b: v7 Native SDXL-Inpainting 1.0 + Laplacian Pyramid Seamless Blending ----
    notify("gen_band", 0.54, "阶段3 · SDXL-Inpainting 1.0 高频窄带补全 + 拉普拉斯多频无缝融合")
    t_gen = time.perf_counter()
    gen_inpainter = GenerativeBandInpainter(cfg, style=style, enable_sd_detail=True)
    gen_backend_used = lama_backend_used
    tex_backend_used = "native-uhd"

    enhancer = DetailEnhancer(cfg)
    for rec in zone_records:
        z_dir = rec["z_dir"]
        base_rgb = rec["base_rgb"]
        native_crop = rec["native_crop"]
        bh, bw = base_rgb.shape[:2]
        nh, nw = native_crop.shape[:2]

        # 1. Unified-mask SDXL-Inpainting + Laplacian Pyramid Seamless Blend per layer (zero 1px white seams!)
        refined_rgbs: List[np.ndarray] = []
        for l_idx, (layer, l_rgb) in enumerate(zip(rec["layers"], rec["lama_rgbs"])):
            r_rgb, gb_name = gen_inpainter.refine_narrow_band(
                lama_rgb=l_rgb,
                orig_rgb=base_rgb,
                visible_mask=layer.visible_mask,
                inpaint_mask=layer.inpaint_mask,
                layer_idx=l_idx,
            )
            if gb_name.startswith("sdxl-inpaint") or gen_backend_used == lama_backend_used:
                gen_backend_used = gb_name
            refined_rgbs.append(r_rgb)
        rec["ours_rgbs"] = refined_rgbs

        # 2. Local Generative Texture Refinement baked into UHD streaming asset!
        if max(nh, nw) >= int(max(bh, bw) * 1.45):
            uhd_base = _fit_multiple8(native_crop, zone_uhd_max)
        else:
            uhd_base, _ = enhancer.enhance(base_rgb, scale=cfg.superres_scale)
            if max(uhd_base.shape[:2]) > zone_uhd_max:
                uhd_base = _fit_multiple8(uhd_base, zone_uhd_max)

        uhd_refined, tex_backend_used = gen_inpainter.refine_uhd_texture_generative(uhd_base, hf_strength=0.55)
        hf_detail = extract_high_freq_detail(uhd_refined, base_rgb)
        _save_rgb(z_dir / "uhd_detail.jpg", uhd_refined, quality=93)
        _save_rgb(z_dir / "detail_hf.png", hf_detail)
        rec["uhd_shape"] = uhd_refined.shape[:2]

    enhancer.release()
    gen_inpainter.release()
    timings["inpaint_and_gen_texture_s"] = round(time.perf_counter() - t_inpaint_start, 3)

    # ---- Stage 4: Per-Layer Independent Depth Estimation + Global Affine Depth Stitching ----
    notify("per_layer_depth", 0.78, f"阶段4 · 分图层独立深度估计 (K={num_layers}) + 全局仿射拼接转换")
    t_pld = time.perf_counter()
    zone_manifests: List[Dict] = []
    inpaint_cov_list: List[float] = []
    per_layer_meta_summary: Dict = {}

    for rec in zone_records:
        z_idx = rec["z_idx"]
        zdef = rec["zdef"]
        z_dir = rec["z_dir"]
        base_rgb = rec["base_rgb"]
        bh, bw = base_rgb.shape[:2]
        layers = rec["layers"]

        aligned_depths, stitched_depth, pld_meta = estimate_and_stitch_per_layer_depths(
            layers=layers,
            layer_rgbs=rec["ours_rgbs"],
            global_depth=rec["z_depth_coarse"],
            base_rgb=base_rgb,
            config=cfg,
            sem_map=rec["z_sem"],
        )
        per_layer_meta_summary = pld_meta

        # Save stitched sharp master depth & normal map!
        _save_gray(z_dir / "depth.png", stitched_depth)
        _save_rgb(z_dir / "depth_ink.jpg", render_ink_depth(stitched_depth), quality=90)
        _save_rgb(z_dir / "depth_color.jpg", render_colormap_depth(stitched_depth), quality=90)
        _save_rgb(z_dir / "normal.png", compute_normal_map(stitched_depth, strength=cfg.normal_strength))

        layer_entries = []
        combined_synth = np.zeros((bh, bw), dtype=np.float32)

        for l_idx, (layer, ours_rgb, trad_rgb, l_depth) in enumerate(
            zip(layers, rec["ours_rgbs"], rec["trad_rgbs"], aligned_depths)
        ):
            ours_file = f"layer_{l_idx}_ours.png"
            trad_file = f"layer_{l_idx}_trad.png"
            depth_file = f"layer_{l_idx}_depth.png"
            synth_file = f"layer_{l_idx}_synth_mask.png"

            _save_rgba(z_dir / ours_file, ours_rgb, layer.render_alpha)
            _save_rgba(z_dir / trad_file, trad_rgb, layer.render_alpha)
            _save_gray(z_dir / depth_file, l_depth)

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
            slot_info = pld_meta["slots"][l_idx] if l_idx < len(pld_meta.get("slots", [])) else {}
            layer_entries.append(
                {
                    "index": l_idx,
                    "name": _layer_label(l_idx, len(layers)),
                    "depthMin": round(layer.depth_min, 4),
                    "depthMax": round(layer.depth_max, 4),
                    "depthMean": round(float(slot_info.get("center", layer.depth_mean)), 4),
                    "inpaintedRatio": round(float(layer.inpaint_mask.mean()), 4),
                    "oursTexture": ours_file,
                    "tradTexture": trad_file,
                    "depthTexture": depth_file,
                    "synthMask": synth_file,
                }
            )

        _save_gray(z_dir / "inpaint_mask_all.png", combined_synth)
        inpaint_cov_list.append(float(combined_synth.mean()))

        uhd_h, uhd_w = rec["uhd_shape"]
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
                "nativeWidth": rec["native_crop"].shape[1],
                "nativeHeight": rec["native_crop"].shape[0],
                "uhdWidth": uhd_w,
                "uhdHeight": uhd_h,
                "assets": {
                    "original": "original.jpg",
                    "originalSr": "uhd_detail.jpg",
                    "detailHf": "detail_hf.png",
                    "depth": "depth.png",
                    "depthM1": "depth_m1.png",
                    "depthGlobal": "depth_global.png",
                    "clpdSem": "clpd_sem.png",
                    "clpdSemVis": "clpd_sem_vis.jpg",
                    "slicLabels": "slic_labels.png",
                    "depthInk": "depth_ink.jpg",
                    "depthColor": "depth_color.jpg",
                    "normal": "normal.png",
                    "waterMask": "water_mask.png",
                    "inpaintMaskAll": "inpaint_mask_all.png",
                },
                "layers": layer_entries,
            }
        )

    timings["per_layer_depth_stitch_s"] = round(time.perf_counter() - t_pld, 3)

    total_s = round(time.perf_counter() - t_total_start, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    timings["total_s"] = total_s

    manifest = {
        "version": 7,
        "id": scene_id,
        "title": title or scene_id,
        "subtitle": subtitle or "极高清山水画立体场景",
        "style": style,
        "layout": layout,
        "width": full_w,
        "height": full_h,
        "aspect": round(full_w / float(full_h), 5),
        "numLayers": num_layers,
        "adaptiveLayering": adapt_meta,
        "perLayerDepth": {
            "enabled": True,
            "model": per_layer_meta_summary.get("model", "DA3MONO-Large"),
            "slots": per_layer_meta_summary.get("slots", []),
        },
        "thresholds": [round(t, 4) for t in global_thresholds],
        "depthMethods": {
            "m1_vit": {"label": "v7 融合主干 (Marigold-v1.1 + DA3MONO-Large)", "model": depth_backbone_tag, "elapsed_s": round(timings.get("da3_depth_s", timings.get("vit_depth_s", 0.0)) + timings.get("marigold_depth_s", 0.0), 3)},
            "clpd_semantic": clpd_meta,
            "defaultWeights": {"m1_vit": 1.0},
        },
        "activeComposition": {
            "preset": "optimal_fusion",
            "weights": {"m1_vit": 1.0},
            "modifiers": compose_meta["modifiers"],
            "steps": compose_meta["steps"],
            "revision": str(int(time.time() * 1000)),
        },
        "overview": {
            "image": "overview.jpg",
            "depth": "depth_overview.png",
            "depthInk": "depth_ink_overview.jpg",
            "depthM1": "depth_m1_overview.jpg",
            "clpdSemVis": "clpd_sem_overview.jpg",
            "paperGrain": "paper_grain.png",
            "width": overview_rgb.shape[1],
            "height": overview_rgb.shape[0],
        },
        "zones": zone_manifests,
        "models": {
            "depth": f"v7 {num_layers}层逐层估深 (Marigold-v1.1 + DA3MONO + CLPD-B5)" if has_marigold else f"v7 {num_layers}层逐层估深 ({depth_backbone_tag})",
            "inpaint": gen_backend_used,
            "superres": tex_backend_used,
            "device": cfg.device,
        },
        "metrics": {
            "timings": timings,
            "peakVramMB": peak_vram_mb,
            "zoneCount": len(zone_manifests),
            "totalInpaintedCoverage": round(float(np.mean(inpaint_cov_list)), 4),
            "dilationPx": 40,
        },
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    notify("done", 1.0, f"v5 自适应 {num_layers} 层生成补全与逐层估深完成（{total_s:.1f}s，峰值显存 {peak_vram_mb:.0f} MB）")
    return manifest


def compose_scene_depth(
    scene_dir: Path,
    weights: Dict[str, float],
    enabled_modifiers: List[str],
    scribbles: Optional[List[Dict]] = None,
    params: Optional[Dict] = None,
    rebuild_layers: bool = False,
    preset: str = "custom",
) -> Dict:
    """
    Live Composable / Stackable Depth Recomputation for any scene!
    Runs the toggled modifier functions across all zones (< 1-3s), and when `rebuild_layers=True`
    re-runs Adaptive Sharp Layering + Angle-Bounded Generative Band Inpainting + Per-Layer Depth Stitching!
    """
    t0 = time.perf_counter()
    manifest_path = scene_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layout = manifest.get("layout", "standard")
    style = manifest.get("style", "blue-green")
    p_all = dict(params or {})
    p_all.setdefault("layout", layout)
    p_all.setdefault("framing", "pingyuan" if layout == "wide-scroll" else "gaoyuan")

    zone_depths: List[Tuple[Dict, Path, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = []
    last_meta: Dict = {}

    for z in manifest["zones"]:
        z_dir = scene_dir / "zones" / z["id"]
        rgb = np.array(Image.open(z_dir / "original.jpg").convert("RGB"))
        base_depths: Dict[str, np.ndarray] = {}
        for key, fname in [("m1_vit", "depth_m1.png"), ("m2_depthpro", "depth_m2.png"), ("m3_semantic", "depth_m3.png")]:
            fp = z_dir / fname
            if fp.exists():
                base_depths[key] = np.array(Image.open(fp).convert("L"), dtype=np.float32) / 255.0
        if not base_depths:
            base_depths["m1_vit"] = np.array(Image.open(z_dir / "depth.png").convert("L"), dtype=np.float32) / 255.0

        sem_map = None
        sem_p = z_dir / "clpd_sem.png"
        if sem_p.exists():
            sem_map = np.array(Image.open(sem_p).convert("L"), dtype=np.uint8)
        elif any(m.startswith("clpd_") for m in enabled_modifiers):
            sem_map, _ = predict_clpd_semantics(rgb)
            Image.fromarray(sem_map, mode="L").save(sem_p, compress_level=3)
            _save_rgb(z_dir / "clpd_sem_vis.jpg", render_clpd_semantic_map(sem_map, rgb), quality=90)

        slic_labels = None
        slic_p = z_dir / "slic_labels.png"
        if slic_p.exists():
            slic_labels = np.array(Image.open(slic_p).convert("L"), dtype=np.uint8)
        elif "tm_contact_order" in enabled_modifiers:
            slic_labels = segment_slic_ink_regions(rgb, max_side=512, max_layers=14)
            Image.fromarray(slic_labels, mode="L").save(slic_p, compress_level=3)

        u0, u1, v0, v1 = z["u0"], z["u1"], z["v0"], z["v1"]
        local_scribbles = []
        for s in (scribbles or []):
            sx, sy = float(s["x"]), float(s["y"])
            if (u0 - 0.05) <= sx <= (u1 + 0.05) and (v0 - 0.05) <= sy <= (v1 + 0.05):
                local_scribbles.append(
                    {
                        "x": (sx - u0) / max(1e-5, u1 - u0),
                        "y": (sy - v0) / max(1e-5, v1 - v0),
                        "radius": float(s.get("radius", 0.03)),
                        "targetDepth": float(s.get("targetDepth", 0.5)),
                    }
                )

        composed, meta = compose_depth_pipeline(
            base_depths=base_depths,
            rgb=rgb,
            weights=weights,
            enabled_modifiers=enabled_modifiers,
            sem_map=sem_map,
            slic_labels=slic_labels,
            scribbles=local_scribbles if local_scribbles else None,
            params=p_all,
        )
        last_meta = meta

        _save_gray(z_dir / "depth.png", composed)
        _save_rgb(z_dir / "depth_ink.jpg", render_ink_depth(composed), quality=90)
        _save_rgb(z_dir / "depth_color.jpg", render_colormap_depth(composed), quality=90)
        _save_rgb(z_dir / "normal.png", compute_normal_map(composed, strength=4.6))

        _, top_sky = detect_silk_or_paper_mask(rgb)
        if sem_map is not None:
            top_sky = np.clip(top_sky | (sem_map == 10).astype(np.uint8), 0, 1)
        zone_depths.append((z, z_dir, rgb, composed, top_sky, sem_map))

    if rebuild_layers:
        num_layers = int(manifest.get("numLayers", 5))
        cfg = PipelineConfig(num_layers=num_layers)
        all_d = np.concatenate([zd[3].ravel()[::8] for zd in zone_depths])
        all_sky = np.concatenate([zd[4].ravel()[::8] for zd in zone_depths])
        _, global_thresholds, _ = estimate_adaptive_layer_count(
            all_d.reshape(-1, 1), top_sky_mask=all_sky.reshape(-1, 1), layout=layout, min_layers=num_layers, max_layers=num_layers
        )
        lama = LaMaInpainter(cfg)
        gen_inp = GenerativeBandInpainter(cfg, style=style, enable_sd_detail=True)
        try:
            for z, z_dir, rgb, composed, top_sky, sem_map in zone_depths:
                layers, _ = segment_adaptive_sharp_layers(
                    depth=composed, rgb=rgb, config=cfg, thresholds=global_thresholds,
                    num_layers=num_layers, top_sky_mask=top_sky, sem_map=sem_map,
                )
                ours_rgbs = []
                for l_idx, layer in enumerate(layers):
                    if l_idx == 0:
                        lama_rgb = rgb.copy()
                    else:
                        lama_rgb, _, _ = lama.inpaint_layer(
                            rgb=rgb, layer_depth=layer.layer_depth, visible_mask=layer.visible_mask,
                            inpaint_mask=layer.inpaint_mask, depth_min=layer.depth_min, depth_max=layer.depth_max,
                        )
                    r_rgb, _ = gen_inp.refine_narrow_band(lama_rgb, rgb, layer.visible_mask, layer.inpaint_mask, layer_idx=l_idx)
                    ours_rgbs.append(r_rgb)
                aligned_depths, stitched_depth, _ = estimate_and_stitch_per_layer_depths(
                    layers=layers, layer_rgbs=ours_rgbs, global_depth=composed, base_rgb=rgb, config=cfg, sem_map=sem_map,
                )
                _save_gray(z_dir / "depth.png", stitched_depth)
                _save_rgb(z_dir / "normal.png", compute_normal_map(stitched_depth, strength=4.6))
                bh, bw = rgb.shape[:2]
                combined_synth = np.zeros((bh, bw), dtype=np.float32)
                for l_idx, (layer, r_rgb, l_d) in enumerate(zip(layers, ours_rgbs, aligned_depths)):
                    _save_rgba(z_dir / f"layer_{l_idx}_ours.png", r_rgb, layer.render_alpha)
                    _save_gray(z_dir / f"layer_{l_idx}_depth.png", l_d)
                    packed = np.stack(
                        [
                            np.clip(layer.synthesized_mask * 255.0, 0, 255),
                            np.clip(layer.crisp_visible * 255.0, 0, 255),
                            np.clip(layer.silhouette_rim * 255.0, 0, 255),
                        ],
                        axis=-1,
                    ).astype(np.uint8)
                    _save_rgb(z_dir / f"layer_{l_idx}_synth_mask.png", packed)
                    combined_synth = np.maximum(combined_synth, layer.synthesized_mask)
                _save_gray(z_dir / "inpaint_mask_all.png", combined_synth)
        finally:
            lama.release()
            gen_inp.release()
        manifest["thresholds"] = [round(t, 4) for t in global_thresholds]

    revision = str(int(time.time() * 1000))
    active_comp = {
        "preset": preset,
        "weights": last_meta.get("weights", weights),
        "modifiers": last_meta.get("modifiers", enabled_modifiers),
        "steps": last_meta.get("steps", []),
        "revision": revision,
    }
    manifest["activeComposition"] = active_comp
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "status": "ok",
        "elapsedMs": elapsed_ms,
        "zoneCount": len(zone_depths),
        "rebuildLayers": rebuild_layers,
        "revision": revision,
        "activeComposition": active_comp,
    }


def apply_scribbles_to_scene(
    scene_dir: Path,
    scribbles: List[Dict],
    weights: Tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> Dict:
    return compose_scene_depth(
        scene_dir=scene_dir,
        weights={"m1_vit": 1.0},
        enabled_modifiers=PRESET_RECIPES["optimal_fusion"]["modifiers"],
        scribbles=scribbles,
        rebuild_layers=False,
    )


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run Guofeng Scroll 3D v5 Adaptive Spatial Layering Pipeline.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--subtitle", default=None)
    parser.add_argument("--style", default="blue-green", choices=["blue-green", "ink-wash"])
    parser.add_argument("--layers", type=int, default=0, help="0 = Adaptive Auto-K (4..8 layers)")
    args = parser.parse_args()

    cfg = PipelineConfig(num_layers=args.layers if args.layers > 0 else 5)
    run_pipeline(
        image_path=args.image,
        scene_id=args.id,
        title=args.title,
        subtitle=args.subtitle,
        style=args.style,
        config=cfg,
        adaptive_layers=(args.layers <= 0),
    )
