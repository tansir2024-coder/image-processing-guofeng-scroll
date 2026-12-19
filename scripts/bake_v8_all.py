"""
Bake all 4 showcase masterpieces with Guofeng Scroll 3D v8 (True-Depth Occlusion-Aware LDI).
Preserves historical versions in `assets/versions/` and writes v8 scenes into `assets/scenes/`.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import PipelineConfig, SCENES_DIR  # noqa: E402
from pipeline.v8.runner_v8 import run_v8_pipeline  # noqa: E402

SCENES = [
    {
        "id": "qianli_jiangshan_bridge",
        "image": ROOT / "assets" / "raw" / "qianli_bridge_uhd.jpg",
        "title": "千里江山图 · 长桥青绿长卷",
        "subtitle": "北宋 · 王希孟（7496×1600 极高清横卷｜v8 真深度 LDI 4分区流式）",
        "style": "blue-green",
        "num_layers": 6,
    },
    {
        "id": "shenzhou_pavilion",
        "image": ROOT / "assets" / "raw" / "shenzhou_pavilion_uhd.jpg",
        "title": "亭柳图 · 湖亭垂柳对照（队友联合）",
        "subtitle": "明 · 沈周（3840×2531 水墨留白湖景｜v8 真深度 LDI + 队友联合对照）",
        "style": "ink-wash",
        "num_layers": 5,
    },
    {
        "id": "xishan_xinglv",
        "image": ROOT / "assets" / "raw" / "xishan_xinglv_uhd.jpg",
        "title": "溪山行旅图 · 高远水墨巨轴",
        "subtitle": "北宋 · 范宽（2809×5633 极高清立轴｜v8 真深度 LDI 2分区流式）",
        "style": "ink-wash",
        "num_layers": 6,
    },
    {
        "id": "zaochun_tu",
        "image": ROOT / "assets" / "raw" / "zaochun_tu_uhd.jpg",
        "title": "早春图 · 三远烟壑云林",
        "subtitle": "北宋 · 郭熙（4272×6240 极高清立轴｜v8 真深度 LDI 2分区流式）",
        "style": "ink-wash",
        "num_layers": 6,
    },
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="Optional subset of scene ids to bake")
    ap.add_argument("--no-cache", action="store_true", help="Re-run Stage 1 depth models from scratch")
    args = ap.parse_args()

    selected = [s for s in SCENES if not args.ids or s["id"] in args.ids]
    cfg = PipelineConfig()
    cache_root = ROOT / "assets" / "v8cache"

    t_all = time.perf_counter()
    for sc in selected:
        t0 = time.perf_counter()
        print(f"\n========== [v8 Bake] {sc['id']} ({sc['title']}) ==========", flush=True)
        m = run_v8_pipeline(
            image_path=sc["image"],
            scene_id=sc["id"],
            title=sc["title"],
            subtitle=sc["subtitle"],
            style=sc["style"],
            output_root=SCENES_DIR,
            config=cfg,
            num_layers=sc["num_layers"],
            cache_dir=cache_root / sc["id"],
            reuse_cached_models=not args.no_cache,
        )
        print(
            f"========== [v8 Done] {sc['id']} in {time.perf_counter() - t0:.1f}s "
            f"| K={m['numLayers']} zones={m['metrics']['zoneCount']} "
            f"vram={m['metrics']['peakVramMB']}MB "
            f"occCov={m['metrics']['avgOccInpaintCoverage']*100:.1f}% ==========",
            flush=True,
        )
    print(f"\nALL {len(selected)} SCENES BAKED IN {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
