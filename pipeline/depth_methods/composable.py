"""
Unified Composable / Stackable Depth Pipeline Registry & Execution Engine
=========================================================================
Every depth estimator & refinement method from BOTH our project and teammate's
`guhua-stereo-viewer` (plus CLPD SegFormer-B5 & Domain Bridge research routes)
is exposed as a decoupled, independently toggleable function that can be freely
stacked in order to explore and lock in the optimal configuration!

Architecture:
  Stage A — Weighted Multi-Frequency Base Fusion (4 independently weighted estimators):
      - `m1_vit`           : Depth-Anything-V2-Large PatchFusion (ours)
      - `m2_depthpro`      : Apple Depth Pro 1536px sharp boundaries (ours)
      - `m3_semantic`      : SAM ViT-B Semantic Instance Stratification (ours)
      - `m4_domain_bridge` : Painting->Photo->Depth Domain Bridge arXiv:2403.03408 (research)

  Stage B — Stackable Functional Modifiers (independently toggleable ON/OFF in order):
      1. `clpd_sky_water`   : CLPD SegFormer-B5 Sky/Water/Cloud disambiguation (research/ours)
      2. `clpd_tree_anchor` : CLPD SegFormer-B5 Tree Root-to-Canopy anchoring (research/ours)
      3. `clpd_arch_boost`  : CLPD SegFormer-B5 Building/Bridge/Boat prominence (research/ours)
      4. `tm_void_prior`    : Teammate VoidPrior blank-silk & mist suppression (guhua-stereo-viewer)
      5. `tm_ink_prior`     : Teammate InkPrior v2 + adaptive confidence fusion (guhua-stereo-viewer)
      6. `tm_contact_order` : Teammate SLIC + Ground Contact-Point Depth Ordering (guhua-stereo-viewer)
      7. `sanyuan_guided`   : Guofeng Three-Distances + mid/far stretch + ink guided filter (ours)
      8. `scribble_refine`  : Sparse interactive brush propagation (ours)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import PipelineConfig
from .clpd_semantic import (
    ID_RIVER,
    apply_clpd_arch_prominence,
    apply_clpd_sky_water,
    apply_clpd_tree_root_anchor,
)
from .common import guided_filter, normalize_robust, optimize_guofeng_depth
from .scribble_refine import refine_depth_scribbles
from .teammate_modules import (
    apply_teammate_contact_order,
    apply_teammate_ink_prior,
    apply_teammate_void_prior,
)


BASE_ESTIMATORS_META: List[Dict[str, Any]] = [
    {
        "id": "m1_vit",
        "name": "ViT 双尺度 (DAV2-Large)",
        "source": "我方",
        "description": "Depth-Anything-V2-Large 全局滑窗 + 560px PatchFusion 局部精修",
        "defaultWeight": 0.35,
    },
    {
        "id": "m2_depthpro",
        "name": "Apple Depth Pro 1536",
        "source": "我方",
        "description": "高频微边界锐化深度估计（适合细小屋宇/树枝轮廓）",
        "defaultWeight": 0.10,
    },
    {
        "id": "m3_semantic",
        "name": "SAM 语义实例分层",
        "source": "我方",
        "description": "Segment Anything 对象级深度统一与远景聚落突出",
        "defaultWeight": 0.35,
    },
    {
        "id": "m4_domain_bridge",
        "name": "古画→写实域桥接",
        "source": "学术前沿",
        "description": "ControlNet-Lineart + SD1.5 转写实摄影再估深 (arXiv:2403.03408)",
        "defaultWeight": 0.20,
    },
]


MODIFIER_SPECS: List[Dict[str, Any]] = [
    {
        "id": "clpd_sky_water",
        "name": "CLPD 天水分域",
        "source": "微调模型",
        "description": "故宫 CLPD 微调 SegFormer-B5 区分天空留白、云雾与水面透视斜坡",
        "defaultEnabled": True,
    },
    {
        "id": "clpd_tree_anchor",
        "name": "CLPD 树根锚定",
        "source": "微调模型",
        "description": "按树干触地根部深度向上锚定树冠，解决前景树木粘连远山问题",
        "defaultEnabled": True,
    },
    {
        "id": "clpd_arch_boost",
        "name": "CLPD 屋桥舟凸显",
        "source": "微调模型",
        "description": "对远景房屋/亭台/长桥/扁舟做实例内聚与微深度凸显",
        "defaultEnabled": True,
    },
    {
        "id": "tm_void_prior",
        "name": "留白云雾压远 (VoidPrior)",
        "source": "队友融合",
        "description": "队友 guhua-stereo-viewer 低笔触平坦区留白/云雾置信度门控压远",
        "defaultEnabled": True,
    },
    {
        "id": "tm_ink_prior",
        "name": "墨色笔触先验 (InkPrior v2)",
        "source": "队友融合",
        "description": "队友 guhua-stereo-viewer 明度/设色门控/DoG笔触密度/三远自适应融合",
        "defaultEnabled": False,
    },
    {
        "id": "tm_contact_order",
        "name": "SLIC 触地点定序",
        "source": "队友融合",
        "description": "队友 guhua-stereo-viewer SLIC 墨色区域分割 + 98%分位触地行单调定序",
        "defaultEnabled": True,
    },
    {
        "id": "sanyuan_guided",
        "name": "三远拉伸与墨线引导",
        "source": "我方",
        "description": "三远纵向先验 + 中远景动态范围拉伸 + 笔触边缘引导滤波",
        "defaultEnabled": True,
    },
]


PRESET_RECIPES: Dict[str, Dict[str, Any]] = {
    "optimal_fusion": {
        "name": "🌟 融合最优配置（推荐）",
        "description": "我方 ViT+SAM + 域桥接 + CLPD语义三件套 + 队友留白/触地点定序",
        "weights": {"m1_vit": 0.35, "m2_depthpro": 0.10, "m3_semantic": 0.35, "m4_domain_bridge": 0.20},
        "modifiers": [
            "clpd_sky_water",
            "clpd_tree_anchor",
            "clpd_arch_boost",
            "tm_void_prior",
            "tm_contact_order",
            "sanyuan_guided",
        ],
    },
    "teammate_classic": {
        "name": "🤝 队友经典管线 (guhua-stereo)",
        "description": "DAV2-Large + 队友 InkPrior v2 + VoidPrior + SLIC 触地点定序",
        "weights": {"m1_vit": 1.0, "m2_depthpro": 0.0, "m3_semantic": 0.0, "m4_domain_bridge": 0.0},
        "modifiers": ["tm_void_prior", "tm_ink_prior", "tm_contact_order"],
    },
    "ours_semantic_v3": {
        "name": "🏔️ 我方 v3 多模语义流",
        "description": "ViT + DepthPro + SAM 实例分层 + 三远边缘引导（无微调/无队友模块）",
        "weights": {"m1_vit": 0.30, "m2_depthpro": 0.15, "m3_semantic": 0.55, "m4_domain_bridge": 0.0},
        "modifiers": ["sanyuan_guided"],
    },
    "academic_clpd_bridge": {
        "name": "🎓 前沿语义+域桥接流",
        "description": "ViT + 古画转写实域桥接 + 故宫 CLPD SegFormer-B5 几何先验",
        "weights": {"m1_vit": 0.45, "m2_depthpro": 0.0, "m3_semantic": 0.15, "m4_domain_bridge": 0.40},
        "modifiers": ["clpd_sky_water", "clpd_tree_anchor", "clpd_arch_boost", "sanyuan_guided"],
    },
    "raw_baseline": {
        "name": "📊 原始 DAV2 基线（消融对照）",
        "description": "仅原始 Depth-Anything-V2-Large，关闭全部后处理函数",
        "weights": {"m1_vit": 1.0, "m2_depthpro": 0.0, "m3_semantic": 0.0, "m4_domain_bridge": 0.0},
        "modifiers": [],
    },
}


def get_composable_schema() -> Dict[str, Any]:
    """Return full declarative schema for the webpage's toggleable function UI."""
    return {
        "estimators": BASE_ESTIMATORS_META,
        "modifiers": MODIFIER_SPECS,
        "presets": PRESET_RECIPES,
    }


def fuse_base_depths(
    base_depths: Dict[str, np.ndarray],
    weights: Dict[str, float],
    rgb: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Multi-frequency weighted fusion of any subset of available base depth maps
    (`m1_vit`, `m2_depthpro`, `m3_semantic`, `m4_domain_bridge`).
    """
    avail = {k: np.asarray(v, dtype=np.float32) for k, v in base_depths.items() if v is not None}
    if not avail:
        raise ValueError("base_depths cannot be empty")

    raw_w = {k: max(0.0, float(weights.get(k, 0.0))) for k in avail}
    w_sum = sum(raw_w.values())
    if w_sum < 1e-6:
        first_k = next(iter(avail))
        norm_w = {k: (1.0 if k == first_k else 0.0) for k in avail}
    else:
        norm_w = {k: v / w_sum for k, v in raw_w.items()}

    active_keys = [k for k, w in norm_w.items() if w > 1e-4]
    if len(active_keys) == 1:
        only_d = normalize_robust(avail[active_keys[0]], 0.5, 99.5)
        return only_d, {k: round(v, 3) for k, v in norm_w.items()}

    # Multi-frequency fusion: smooth macro blend + enhanced micro-edge detail transfer
    hf_boost = {"m1_vit": 0.85, "m2_depthpro": 1.25, "m3_semantic": 1.25, "m4_domain_bridge": 1.05}
    low_acc = np.zeros_like(avail[active_keys[0]], dtype=np.float32)
    high_acc = np.zeros_like(avail[active_keys[0]], dtype=np.float32)
    hw_sum = 0.0

    for k in active_keys:
        d = avail[k]
        w = norm_w[k]
        lp = cv2.GaussianBlur(d, (0, 0), sigmaX=12.0)
        hp = d - lp
        low_acc += w * lp
        hb = w * hf_boost.get(k, 1.0)
        high_acc += hb * hp
        hw_sum += hb

    fused = low_acc + 1.10 * (high_acc / max(hw_sum, 1e-6))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    fused = 0.78 * guided_filter(gray, fused, radius=4, eps=3e-4) + 0.22 * fused
    return normalize_robust(fused, 0.5, 99.5), {k: round(v, 3) for k, v in norm_w.items()}


def compose_depth_pipeline(
    base_depths: Dict[str, np.ndarray],
    rgb: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
    enabled_modifiers: Optional[List[str]] = None,
    sem_map: Optional[np.ndarray] = None,
    slic_labels: Optional[np.ndarray] = None,
    scribbles: Optional[List[Dict]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Execute the complete stackable/composable depth pipeline in deterministic order:
      1. Multi-frequency base fusion of enabled estimators (`weights`)
      2. Sequentially apply every toggled-ON modifier function in `enabled_modifiers`
      3. Apply optional interactive sparse scribbles
    Returns `(final_depth [0,1] float32, trace_metadata)`.
    """
    t0 = time.perf_counter()
    p = params or {}
    w_dict = weights if weights is not None else PRESET_RECIPES["optimal_fusion"]["weights"]
    mods = list(enabled_modifiers) if enabled_modifiers is not None else list(PRESET_RECIPES["optimal_fusion"]["modifiers"])

    depth, used_weights = fuse_base_depths(base_depths, w_dict, rgb)
    step_logs: List[Dict[str, Any]] = []

    # Prepare CLPD water mask for VoidPrior synergy if both are enabled
    clpd_water_mask = None
    if sem_map is not None and "clpd_sky_water" in mods:
        sm = sem_map if sem_map.shape[:2] == depth.shape[:2] else cv2.resize(
            sem_map, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        clpd_water_mask = (sm == ID_RIVER).astype(np.float32)

    # Canonical execution order so toggling checkboxes always composes stably & predictably
    canonical_order = [
        "clpd_sky_water",
        "clpd_tree_anchor",
        "clpd_arch_boost",
        "tm_void_prior",
        "tm_ink_prior",
        "tm_contact_order",
        "sanyuan_guided",
    ]
    ordered_mods = [m for m in canonical_order if m in mods] + [m for m in mods if m not in canonical_order]

    for mod_id in ordered_mods:
        tm = time.perf_counter()
        meta: Dict[str, Any] = {}
        if mod_id == "clpd_sky_water" and sem_map is not None:
            depth, meta = apply_clpd_sky_water(
                depth,
                rgb,
                sem_map,
                sky_strength=float(p.get("sky_strength", 0.92)),
                water_strength=float(p.get("water_strength", 0.72)),
                cloud_strength=float(p.get("cloud_strength", 0.55)),
            )
        elif mod_id == "clpd_tree_anchor" and sem_map is not None:
            depth, meta = apply_clpd_tree_root_anchor(
                depth,
                rgb,
                sem_map,
                anchor_strength=float(p.get("tree_anchor_strength", 0.78)),
                forward_margin=float(p.get("tree_margin", 0.045)),
            )
        elif mod_id == "clpd_arch_boost" and sem_map is not None:
            depth, meta = apply_clpd_arch_prominence(
                depth,
                rgb,
                sem_map,
                boost=float(p.get("arch_boost", 0.065)),
                cohesion=float(p.get("arch_cohesion", 0.78)),
            )
        elif mod_id == "tm_void_prior":
            depth, meta = apply_teammate_void_prior(
                depth,
                rgb,
                void_strength=float(p.get("void_strength", 0.72)),
                clpd_water_mask=clpd_water_mask,
            )
        elif mod_id == "tm_ink_prior":
            depth, meta = apply_teammate_ink_prior(
                depth,
                rgb,
                alpha=float(p.get("ink_alpha", 0.55)),
                framing=str(p.get("framing", "gaoyuan")),
            )
        elif mod_id == "tm_contact_order":
            depth, meta = apply_teammate_contact_order(
                depth,
                rgb,
                region_labels=slic_labels,
                beta=float(p.get("contact_beta", 0.45)),
                blend_strength=float(p.get("contact_blend", 0.55)),
            )
        elif mod_id == "sanyuan_guided":
            cfg_tmp = PipelineConfig(
                guided_radius=int(p.get("guided_radius", 5)),
                guided_eps=float(p.get("guided_eps", 4e-4)),
                midfar_gamma=float(p.get("midfar_gamma", 0.80)),
            )
            depth, _, _ = optimize_guofeng_depth(
                rgb,
                depth,
                cfg_tmp,
                layout=str(p.get("layout", "standard")),
                macro_weight_override=float(p.get("sanyuan_vert", 0.14)),
            )
            meta = {"applied": True}
        else:
            continue

        step_logs.append(
            {
                "id": mod_id,
                "elapsed_ms": round((time.perf_counter() - tm) * 1000.0, 1),
                "meta": meta,
            }
        )

    if scribbles:
        ts = time.perf_counter()
        depth = refine_depth_scribbles(rgb, depth, scribbles)
        step_logs.append(
            {
                "id": "scribble_refine",
                "elapsed_ms": round((time.perf_counter() - ts) * 1000.0, 1),
                "meta": {"strokes": len(scribbles)},
            }
        )

    return depth.astype(np.float32), {
        "weights": used_weights,
        "modifiers": [s["id"] for s in step_logs],
        "steps": step_logs,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
