from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import torch

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
SCENES_DIR = ASSETS_DIR / "scenes"


@dataclass
class PipelineConfig:
    """Configuration for the Guofeng Scroll 3D preprocessing pipeline."""

    # Input sizing
    max_size: int = 1280

    # Depth estimation (Depth Anything V2 via HuggingFace transformers)
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Base-hf"
    depth_fallback_models: tuple[str, ...] = (
        "depth-anything/Depth-Anything-V2-Small-hf",
        "depth-anything/Depth-Anything-V2-Large-hf",
    )

    # Guofeng depth post-processing
    guided_radius: int = 16
    guided_eps: float = 1e-3
    blank_space_strength: float = 0.28
    normal_strength: float = 4.2

    # Multi-layer continuous surface splitting
    num_layers: int = 4
    dilation_px: int = 64  # safety margin for large-angle parallax (+/- 22 deg)
    feather_px: int = 3
    min_component_ratio: float = 0.0008

    # Inpainting
    use_lama: bool = True
    generate_traditional_control: bool = True

    # Super-resolution & dynamic zoom detail assets
    use_superres: bool = True
    superres_scale: int = 2
    superres_tile_size: int = 512
    ink_preserve_alpha: float = 0.22  # preserve authentic brush texture

    # Runtime
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
    fp16: bool = True
    models_dir: Path = MODELS_DIR
