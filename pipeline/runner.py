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
from .depth_methods import (
    PRESET_RECIPES,
    compose_depth_pipeline,
    compute_normal_map,
    detect_silk_or_paper_mask,
    detect_water_mask,
    estimate_depth_depthpro,
    estimate_depth_domain_bridge,
    estimate_depth_semantic_sam,
    estimate_depth_vit_patchfusion,
    get_composable_schema,
    predict_clpd_semantics,
    refine_depth_scribbles,
    render_clpd_semantic_map,
    render_colormap_depth,
    render_ink_depth,
    segment_slic_ink_regions,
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


def run_pipeline(
    image_path: str | Path,
    scene_id: str,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    style: str = "blue-green",
    output_root: Path = SCENES_DIR,
    config: Optional[PipelineConfig] = None,
    fusion_weights: Optional[Dict[str, float]] = None,
    enabled_modifiers: Optional[List[str]] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict:
    """
    Guofeng Scroll 3D v4 Composable Pipeline — Decoupled & Stackable Multi-Paradigm Engine:
      Base Estimators (4):
        - m1_vit           : Depth-Anything-V2-Large PatchFusion (ours)
        - m2_depthpro      : Apple Depth Pro 1536px sharp edges (ours)
        - m3_semantic      : SAM ViT-B instance stratification (ours)
        - m4_domain_bridge : Painting->Photo->Depth Domain Bridge (arXiv:2403.03408)
      Stackable Modifiers (7+ toggleable functions):
        - CLPD SegFormer-B5 (Sky/Water plane, Tree Root Anchor, Building/Bridge/Boat Prominence)
        - Teammate `guhua-stereo-viewer` (VoidPrior, InkPrior v2, SLIC + Contact-Point Ordering)
        - Guofeng Three-Distances + Ink Guided Filter + Interactive Scribble Brush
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

    # ---- Base Estimator 1: Depth-Anything-V2-Large PatchFusion ----
    notify("depth_m1", 0.08, "基底1 · ViT双尺度深度估计 (Depth-Anything-V2-Large PatchFusion)")
    res_m1 = estimate_depth_vit_patchfusion(work_rgb, cfg, layout=layout)
    timings["m1_vit_s"] = res_m1.elapsed_s

    # ---- Base Estimator 2: Apple Depth Pro 1536px ----
    notify("depth_m2", 0.18, "基底2 · 高频锐边深度估计 (Apple Depth Pro 1536px)")
    res_m2 = estimate_depth_depthpro(work_rgb, cfg, layout=layout)
    timings["m2_depthpro_s"] = res_m2.elapsed_s

    # ---- Base Estimator 3: SAM Semantic Instance Stratification ----
    notify("depth_m3", 0.28, "基底3 · SAM 语义实例分割深度精修 (对象级层次分离)")
    ref_for_sam = (0.75 * res_m1.depth + 0.25 * res_m2.depth).astype(np.float32)
    res_m3 = estimate_depth_semantic_sam(work_rgb, ref_for_sam, cfg, layout=layout)
    timings["m3_semantic_s"] = res_m3.elapsed_s

    # ---- Base Estimator 4: Painting->Photo Domain Bridge (arXiv:2403.03408) ----
    notify("depth_m4", 0.36, "基底4 · 古画写实域桥接估深 (ControlNet-Lineart + SD1.5)")
    res_m4, bridged_photo_rgb = estimate_depth_domain_bridge(work_rgb, cfg, layout=layout)
    timings["m4_domain_bridge_s"] = res_m4.elapsed_s
    bridge_available = res_m4.model_name != "domain-bridge-unavailable"

    # ---- CLPD Fine-Tuned SegFormer-B5 14-Class Semantic Parser ----
    notify("clpd_sem", 0.42, "微调语义 · 故宫 CLPD 14类山水语义解析 (SegFormer-B5)")
    sem_global, clpd_meta = predict_clpd_semantics(work_rgb, cfg)
    timings["clpd_semantic_s"] = clpd_meta["elapsed_s"]

    # ---- Teammate SLIC Lab-Merge Ink Region Segmentation ----
    t_slic = time.perf_counter()
    slic_global = segment_slic_ink_regions(work_rgb, max_side=512, max_layers=14)
    timings["teammate_slic_s"] = round(time.perf_counter() - t_slic, 3)

    # ---- Composable Stackable Pipeline Execution ----
    notify("compose", 0.46, "执行可叠加函数管线（CLPD语义三件套 + 队友先验/触地点定序 + 三远引导）")
    default_preset = PRESET_RECIPES["optimal_fusion"]
    if isinstance(fusion_weights, (tuple, list)):
        w_dict = {
            "m1_vit": float(fusion_weights[0]),
            "m2_depthpro": float(fusion_weights[1]),
            "m3_semantic": float(fusion_weights[2]),
            "m4_domain_bridge": 0.20 if bridge_available else 0.0,
        }
    elif isinstance(fusion_weights, dict):
        w_dict = dict(fusion_weights)
    else:
        w_dict = dict(default_preset["weights"])
        if not bridge_available:
            w_dict["m4_domain_bridge"] = 0.0

    active_mods = list(enabled_modifiers) if enabled_modifiers is not None else list(default_preset["modifiers"])
    base_depths_global = {
        "m1_vit": res_m1.depth,
        "m2_depthpro": res_m2.depth,
        "m3_semantic": res_m3.depth,
        "m4_domain_bridge": res_m4.depth if bridge_available else res_m1.depth,
    }
    depth_opt, compose_meta = compose_depth_pipeline(
        base_depths=base_depths_global,
        rgb=work_rgb,
        weights=w_dict,
        enabled_modifiers=active_mods,
        sem_map=sem_global,
        slic_labels=slic_global,
        params={"layout": layout, "framing": "pingyuan" if layout == "wide-scroll" else "gaoyuan"},
    )
    timings["compose_s"] = round(compose_meta["elapsed_ms"] / 1000.0, 3)

    _, top_sky_silk = detect_silk_or_paper_mask(work_rgb)
    # Combine CLPD semantic sky (ID=10) with hole-filled top silk mask for spotless Layer 0
    top_sky_global = np.clip(top_sky_silk | ((sem_global == 10).astype(np.uint8)), 0, 1)
    global_thresholds = compute_global_depth_thresholds(depth_opt, cfg.num_layers, top_sky_mask=top_sky_global)
    water_global = np.maximum(
        detect_water_mask(work_rgb, depth_opt),
        cv2.GaussianBlur((sem_global == 1).astype(np.float32), (0, 0), 3.0) * 0.85,
    ).astype(np.float32)

    # Save global overview diagnostic maps (great for thesis figures & visual verification!)
    ov_size = (overview_rgb.shape[1], overview_rgb.shape[0])
    _save_gray(out_dir / "depth_overview.png", cv2.resize(depth_opt, ov_size))
    _save_rgb(out_dir / "depth_ink_overview.jpg", render_ink_depth(cv2.resize(depth_opt, ov_size)), quality=90)
    _save_rgb(out_dir / "depth_m1_overview.jpg", render_ink_depth(cv2.resize(res_m1.depth, ov_size)), quality=90)
    _save_rgb(out_dir / "depth_m2_overview.jpg", render_ink_depth(cv2.resize(res_m2.depth, ov_size)), quality=90)
    _save_rgb(out_dir / "depth_m3_overview.jpg", render_ink_depth(cv2.resize(res_m3.depth, ov_size)), quality=90)
    _save_rgb(out_dir / "depth_m4_overview.jpg", render_ink_depth(cv2.resize(res_m4.depth, ov_size)), quality=90)
    _save_rgb(
        out_dir / "clpd_sem_overview.jpg",
        render_clpd_semantic_map(cv2.resize(sem_global, ov_size, interpolation=cv2.INTER_NEAREST), overview_rgb),
        quality=90,
    )
    _save_rgb(
        out_dir / "domain_bridge_overview.jpg",
        cv2.resize(bridged_photo_rgb, ov_size, interpolation=cv2.INTER_AREA),
        quality=90,
    )

    # ---- Per-Zone Layering + LaMa Joint Inpainting + Export All 3 Depth Channels ----
    notify("zones", 0.48, f"构建 {len(zone_defs)} 个无缝重叠分区（5层 + LaMa/传统对照组 + 三法深度资产）")
    t_inpaint_start = time.perf_counter()
    lama = LaMaInpainter(cfg)
    lama_backend_used = "none"

    zone_manifests: List[Dict] = []
    zone_base_max = 1024 if len(zone_defs) > 1 else cfg.max_size
    zone_uhd_max = 2048
    pending_sr_zones: List[Tuple[int, Path, np.ndarray, np.ndarray]] = []
    inpaint_cov_list: List[float] = []

    for z_idx, zdef in enumerate(zone_defs):
        z_dir = zones_root / zdef["id"]
        z_dir.mkdir(parents=True, exist_ok=True)
        pct = 0.48 + 0.36 * (z_idx / max(len(zone_defs), 1))
        notify("zones", pct, f"处理分区 {z_idx + 1}/{len(zone_defs)}（5层抠图 + LaMa 联合补全）")

        x0, y0, x1, y1 = zdef["x0"], zdef["y0"], zdef["x1"], zdef["y1"]
        native_crop = full_rgb[y0:y1, x0:x1]
        base_rgb = _fit_multiple8(native_crop, zone_base_max)
        bh, bw = base_rgb.shape[:2]

        wx0 = int(round(zdef["u0"] * work_w))
        wx1 = max(wx0 + 8, int(round(zdef["u1"] * work_w)))
        wy0 = int(round(zdef["v0"] * work_h))
        wy1 = max(wy0 + 8, int(round(zdef["v1"] * work_h)))

        z_depth = cv2.resize(depth_opt[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_d1 = cv2.resize(res_m1.depth[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_d2 = cv2.resize(res_m2.depth[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_d3 = cv2.resize(res_m3.depth[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_d4 = cv2.resize(base_depths_global["m4_domain_bridge"][wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_sem = cv2.resize(sem_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_NEAREST)
        z_slic = cv2.resize(slic_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_NEAREST)
        z_water = cv2.resize(water_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)
        z_top_sky = cv2.resize(top_sky_global[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_NEAREST)

        _save_rgb(z_dir / "original.jpg", base_rgb, quality=92)
        _save_gray(z_dir / "depth.png", z_depth)
        # Export all 4 decoupled base depth maps + CLPD 14-class semantic map + Teammate SLIC regions!
        _save_gray(z_dir / "depth_m1.png", z_d1)
        _save_gray(z_dir / "depth_m2.png", z_d2)
        _save_gray(z_dir / "depth_m3.png", z_d3)
        _save_gray(z_dir / "depth_m4.png", z_d4)
        Image.fromarray(z_sem.astype(np.uint8), mode="L").save(z_dir / "clpd_sem.png", compress_level=3)
        _save_rgb(z_dir / "clpd_sem_vis.jpg", render_clpd_semantic_map(z_sem, base_rgb), quality=90)
        Image.fromarray(z_slic.astype(np.uint8), mode="L").save(z_dir / "slic_labels.png", compress_level=3)
        _save_rgb(z_dir / "depth_ink.jpg", render_ink_depth(z_depth), quality=90)
        _save_rgb(z_dir / "depth_color.jpg", render_colormap_depth(z_depth), quality=90)
        _save_rgb(z_dir / "normal.png", compute_normal_map(z_depth, strength=cfg.normal_strength))
        _save_gray(z_dir / "water_mask.png", z_water)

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
                    "depthM1": "depth_m1.png",
                    "depthM2": "depth_m2.png",
                    "depthM3": "depth_m3.png",
                    "depthM4": "depth_m4.png",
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

    lama.release()
    timings["inpainting_and_layering_s"] = round(time.perf_counter() - t_inpaint_start, 3)

    # ---- Ultra-HD Detail Texture per Zone ----
    notify("superres", 0.86, "生成各分区超清细节贴图（原生极高清 / Real-ESRGAN 超分）")
    t_sr = time.perf_counter()
    enhancer = DetailEnhancer(cfg)
    sr_backend_used = "native-uhd"

    for z_idx, z_dir, base_rgb, native_crop in pending_sr_zones:
        bh, bw = base_rgb.shape[:2]
        nh, nw = native_crop.shape[:2]
        if max(nh, nw) >= int(max(bh, bw) * 1.45):
            uhd_rgb = _fit_multiple8(native_crop, zone_uhd_max)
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
        "version": 4,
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
        "depthMethods": {
            "m1_vit": {"label": res_m1.label, "model": res_m1.model_name, "elapsed_s": res_m1.elapsed_s},
            "m2_depthpro": {"label": res_m2.label, "model": res_m2.model_name, "elapsed_s": res_m2.elapsed_s},
            "m3_semantic": {
                "label": res_m3.label,
                "model": res_m3.model_name,
                "elapsed_s": res_m3.elapsed_s,
                "instances": res_m3.meta.get("instances", 0),
            },
            "m4_domain_bridge": {
                "label": res_m4.label,
                "model": res_m4.model_name,
                "elapsed_s": res_m4.elapsed_s,
                "available": bridge_available,
            },
            "clpd_semantic": clpd_meta,
            "defaultWeights": compose_meta["weights"],
        },
        "activeComposition": {
            "preset": "optimal_fusion",
            "weights": compose_meta["weights"],
            "modifiers": compose_meta["modifiers"],
            "steps": compose_meta["steps"],
            "revision": str(int(time.time() * 1000)),
        },
        "overview": {
            "image": "overview.jpg",
            "depth": "depth_overview.png",
            "depthInk": "depth_ink_overview.jpg",
            "depthM1": "depth_m1_overview.jpg",
            "depthM2": "depth_m2_overview.jpg",
            "depthM3": "depth_m3_overview.jpg",
            "depthM4": "depth_m4_overview.jpg",
            "clpdSemVis": "clpd_sem_overview.jpg",
            "domainBridgePhoto": "domain_bridge_overview.jpg",
            "paperGrain": "paper_grain.png",
            "width": overview_rgb.shape[1],
            "height": overview_rgb.shape[0],
        },
        "zones": zone_manifests,
        "models": {
            "depth": f"v4 Composable ({res_m1.model_name.split()[0]} + DepthPro + SAM + DomainBridge + CLPD-B5 + Teammate)",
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
    notify("done", 1.0, f"v4 可叠加融合管线预处理完成（总耗时 {total_s:.1f}s，峰值显存 {peak_vram_mb:.0f} MB）")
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
    Runs the exact toggled subset of base estimators (m1..m4) and stackable modifier functions
    (CLPD sky/water/tree/arch + Teammate VoidPrior/InkPrior/SLIC-Contact + Sanyuan Guided + Scribbles)
    across all zones in ~0.5-1.5s.
    Optionally (`rebuild_layers=True`) re-bakes all 5 crisp LaMa-inpainted layers to lock in
    the winning configuration for Exploded View and wide-angle parallax!
    """
    t0 = time.perf_counter()
    manifest_path = scene_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layout = manifest.get("layout", "standard")
    p_all = dict(params or {})
    p_all.setdefault("layout", layout)
    p_all.setdefault("framing", "pingyuan" if layout == "wide-scroll" else "gaoyuan")

    zone_depths: List[Tuple[Dict, Path, np.ndarray, np.ndarray, np.ndarray]] = []
    last_meta: Dict = {}

    for z in manifest["zones"]:
        z_dir = scene_dir / "zones" / z["id"]
        rgb = np.array(Image.open(z_dir / "original.jpg").convert("RGB"))
        h, w = rgb.shape[:2]

        base_depths: Dict[str, np.ndarray] = {}
        for key, fname in [
            ("m1_vit", "depth_m1.png"),
            ("m2_depthpro", "depth_m2.png"),
            ("m3_semantic", "depth_m3.png"),
            ("m4_domain_bridge", "depth_m4.png"),
        ]:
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

        # Map global scribbles into local zone normalized coords
        u0, u1 = z["u0"], z["u1"]
        v0, v1 = z["v0"], z["v1"]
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
        zone_depths.append((z, z_dir, rgb, composed, top_sky))

    if rebuild_layers:
        cfg = PipelineConfig(num_layers=int(manifest.get("numLayers", 5)))
        # Compute shared thresholds across all zone depth maps
        all_d = np.concatenate([zd[3].ravel()[::8] for zd in zone_depths])
        all_sky = np.concatenate([zd[4].ravel()[::8] for zd in zone_depths])
        global_thresholds = compute_global_depth_thresholds(
            all_d.reshape(-1, 1), cfg.num_layers, top_sky_mask=all_sky.reshape(-1, 1)
        )
        lama = LaMaInpainter(cfg)
        try:
            for z, z_dir, rgb, composed, top_sky in zone_depths:
                layers, _, _ = segment_depth_layers(
                    composed,
                    cfg,
                    rgb_guide=rgb,
                    fixed_thresholds=global_thresholds,
                    top_sky_mask=top_sky,
                )
                bh, bw = rgb.shape[:2]
                combined_synth = np.zeros((bh, bw), dtype=np.float32)
                for l_idx, layer in enumerate(layers):
                    ours_rgb, ours_depth, _ = lama.inpaint_layer(
                        rgb=rgb,
                        layer_depth=layer.layer_depth,
                        visible_mask=layer.visible_mask,
                        inpaint_mask=layer.inpaint_mask,
                        depth_min=layer.depth_min,
                        depth_max=layer.depth_max,
                    )
                    _save_rgba(z_dir / f"layer_{l_idx}_ours.png", ours_rgb, layer.render_alpha)
                    _save_gray(z_dir / f"layer_{l_idx}_depth.png", ours_depth)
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
    weights: Tuple[float, float, float] = (0.30, 0.40, 0.30),
) -> Dict:
    """
    Fast (< 1s) Route 3b interactive sparse scribble refinement:
    Updates each zone's fused depth + normal map using edge-aware ink-guided propagation
    from sparse user strokes without re-running heavy neural inference!
    """
    t0 = time.perf_counter()
    manifest_path = scene_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    w1, w2, w3 = [max(0.0, float(x)) for x in weights]
    ws = max(1e-6, w1 + w2 + w3)
    w1, w2, w3 = w1 / ws, w2 / ws, w3 / ws

    updated_zones = 0
    for z in manifest["zones"]:
        z_dir = scene_dir / "zones" / z["id"]
        rgb = np.array(Image.open(z_dir / "original.jpg").convert("RGB"))
        d1 = np.array(Image.open(z_dir / "depth_m1.png").convert("L"), dtype=np.float32) / 255.0
        d2 = np.array(Image.open(z_dir / "depth_m2.png").convert("L"), dtype=np.float32) / 255.0
        d3 = np.array(Image.open(z_dir / "depth_m3.png").convert("L"), dtype=np.float32) / 255.0
        fused = np.clip(w1 * d1 + w2 * d2 + w3 * d3, 0.0, 1.0).astype(np.float32)

        # Map global normalized scribbles (u, v) into this zone's local [0..1] coords
        u0, u1 = z["u0"], z["u1"]
        v0, v1 = z["v0"], z["v1"]
        local_scribbles = []
        for s in scribbles:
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

        if local_scribbles:
            refined = refine_depth_scribbles(rgb, fused, local_scribbles)
            updated_zones += 1
        else:
            refined = fused

        _save_gray(z_dir / "depth.png", refined)
        _save_rgb(z_dir / "depth_ink.jpg", render_ink_depth(refined), quality=90)
        _save_rgb(z_dir / "depth_color.jpg", render_colormap_depth(refined), quality=90)
        _save_rgb(z_dir / "normal.png", compute_normal_map(refined, strength=4.6))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {"status": "ok", "updatedZones": updated_zones, "elapsedMs": elapsed_ms}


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
    parser = argparse.ArgumentParser(description="Run Guofeng Scroll 3D v3 Multi-Method Pipeline.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--subtitle", default=None)
    parser.add_argument("--style", default="blue-green", choices=["blue-green", "ink-wash"])
    parser.add_argument("--layers", type=int, default=5)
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
