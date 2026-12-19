"""Decoupled composable depth estimation paradigms, CLPD semantic priors, teammate modules & fusion engine."""

from .clpd_semantic import (
    CLPD_CLASSES,
    CLPD_PALETTE,
    apply_clpd_arch_prominence,
    apply_clpd_sky_water,
    apply_clpd_tree_root_anchor,
    is_clpd_model_ready,
    predict_clpd_semantics,
    render_clpd_semantic_map,
)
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
from .composable import (
    BASE_ESTIMATORS_META,
    MODIFIER_SPECS,
    PRESET_RECIPES,
    compose_depth_pipeline,
    fuse_base_depths,
    get_composable_schema,
)
from .fusion import fuse_depth_methods
from .method_da3 import estimate_depth_da3
from .method_depthpro import estimate_depth_depthpro
from .method_domain_bridge import estimate_depth_domain_bridge
from .method_marigold import estimate_depth_marigold
from .method_semantic_sam import estimate_depth_semantic_sam
from .method_vit import estimate_depth_vit_patchfusion
from .scribble_refine import refine_depth_scribbles
from .teammate_modules import (
    apply_teammate_contact_order,
    apply_teammate_ink_prior,
    apply_teammate_void_prior,
    segment_slic_ink_regions,
)

__all__ = [
    "DepthResult",
    "CLPD_CLASSES",
    "CLPD_PALETTE",
    "BASE_ESTIMATORS_META",
    "MODIFIER_SPECS",
    "PRESET_RECIPES",
    "estimate_depth_vit_patchfusion",
    "estimate_depth_da3",
    "estimate_depth_marigold",
    "estimate_depth_depthpro",
    "estimate_depth_semantic_sam",
    "estimate_depth_domain_bridge",
    "predict_clpd_semantics",
    "is_clpd_model_ready",
    "render_clpd_semantic_map",
    "apply_clpd_sky_water",
    "apply_clpd_tree_root_anchor",
    "apply_clpd_arch_prominence",
    "apply_teammate_ink_prior",
    "apply_teammate_void_prior",
    "apply_teammate_contact_order",
    "segment_slic_ink_regions",
    "fuse_base_depths",
    "compose_depth_pipeline",
    "get_composable_schema",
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
