"""Preprocess all 3 authentic ultra-HD Chinese landscape masterpieces with partitioned tiling."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import PipelineConfig
from pipeline.runner import run_pipeline
from pipeline.sample_paintings import ensure_sample_paintings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    samples = ensure_sample_paintings()
    cfg = PipelineConfig(
        max_size=1280,
        num_layers=5,
        dilation_px=64,
        enable_patch_fusion=True,
        fine_patch_size=560,
        fine_detail_weight=0.44,
        midfar_gamma=0.78,
        use_lama=True,
        use_superres=True,
    )
    for item in samples:
        print(f"\n=== Processing {item['title']} ({item['id']}) ===")
        manifest = run_pipeline(
            image_path=item["path"],
            scene_id=item["id"],
            title=item["title"],
            subtitle=item["subtitle"],
            style=item["style"],
            config=cfg,
            adaptive_layers=True,
        )
        print(
            f"Done: {manifest['id']} | Layout={manifest['layout']} | Zones={manifest['metrics']['zoneCount']} | "
            f"Models={manifest['models']} | Timings={manifest['metrics']['timings']} | "
            f"PeakVRAM={manifest['metrics']['peakVramMB']}MB"
        )


if __name__ == "__main__":
    main()
