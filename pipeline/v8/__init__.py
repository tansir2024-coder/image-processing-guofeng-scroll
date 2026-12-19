"""
Guofeng Scroll 3D v8 — True-Depth Occlusion-Aware LDI Pipeline
===============================================================
  1. depth_engine : Painting-grade composite depth (Uncorrupted Marigold v1.1 + CLPD SegFormer-B5
                    + Sky/Water-Masked Multi-Scale DA3MONO-Large + Chinese painting structural &
                    atmospheric priors + CUDA Joint Bilateral 1px edge snapping).
  2. ldi_layers   : Globally consistent True-Depth LDI decomposition (Type-1 continuous seam-free
                    overlap on lakes/gradual slopes vs Type-2 razor-sharp occlusion tearing with
                    angle-bounded hidden bands).
  3. runner_v8    : End-to-end offline preprocessing + LaMa + water/rock dual-prompt native-res
                    tiled SDXL-Inpainting 1.0 + Laplacian Pyramid blending + UHD streaming assets.
"""

from .depth_engine import run_v8_depth_engine
from .ldi_layers import LDISheet, build_ldi_global_label_map, choose_ldi_thresholds, extract_zone_ldi_sheets
from .runner_v8 import run_v8_pipeline

__all__ = [
    "LDISheet",
    "build_ldi_global_label_map",
    "choose_ldi_thresholds",
    "extract_zone_ldi_sheets",
    "run_v8_depth_engine",
    "run_v8_pipeline",
]
