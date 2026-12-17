"""Decoupled functional depth estimation paradigms & fusion engine."""

from .common import (
    DepthResult,
    compute_normal_map,
    detect_silk_or_paper_mask,
    detect_water_mask,
    guided_filter,
    optimize_guofeng_depth,
    render_colormap_depth,
    render_ink_depth,
)
from .fusion import fuse_depth_methods
from .method_depthpro import estimate_depth_depthpro
from .method_semantic_sam import estimate_depth_semantic_sam
from .method_vit import estimate_depth_vit_patchfusion
from .scribble_refine import refine_depth_scribbles

__all__ = [
    "DepthResult",
    "estimate_depth_vit_patchfusion",
    "estimate_depth_depthpro",
    "estimate_depth_semantic_sam",
    "fuse_depth_methods",
    "refine_depth_scribbles",
    "compute_normal_map",
    "detect_silk_or_paper_mask",
    "detect_water_mask",
    "guided_filter",
    "optimize_guofeng_depth",
    "render_colormap_depth",
    "render_ink_depth",
]
