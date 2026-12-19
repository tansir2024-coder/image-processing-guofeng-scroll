"""
Batch-bake teammate (`tpuyoung123/guhua-stereo-viewer`, commit 0dfdd0e) showcase scenes
into `assets/teammate/` for one-click viewing in the Guofeng Scroll 3D web interface.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import ASSETS_DIR
from pipeline.teammate_runner import run_teammate_pipeline

RAW_TM = ASSETS_DIR / "raw" / "teammate"

SHOWCASES = [
    {
        "scene_id": "xishan_crop",
        "image": RAW_TM / "xishan_crop_trees_2048.jpg",
        "title": "北宋·范宽《溪山行旅图》局部",
        "subtitle": "队友主素材 · DAV2-L + InkPrior v2 + 触地定序 + 立牌侧视",
        "captions": "山脊 · 云雾 · 远峰,浅崖 · 坡地,前景松树 · 巨石",
        "linked_scene_id": "xishan_xinglv",
        "use_slimsam": False,
        "framing": "gaoyuan",
    },
    {
        "scene_id": "shenzhou_pavilion",
        "image": RAW_TM / "shenzhou_pavilion.jpg",
        "title": "明·沈周《亭柳图》",
        "subtitle": "队友主素材 · 高清浅绛立轴 · 湖面水亭与前景垂柳",
        "captions": "远山 · 天空留白,湖面 · 水亭,垂柳 · 前景岩石",
        "linked_scene_id": "shenzhou_pavilion",
        "use_slimsam": True,
        "framing": "pingyuan",
    },
    {
        "scene_id": "zhashibiao_album",
        "image": RAW_TM / "zhashibiao_landscape_album_132920.jpg",
        "title": "清·查士标《仿倪瓒山水》",
        "subtitle": "队友新增浅底测试集 · SlimSAM 景物整体掩码约束示例",
        "captions": "远山 · 留白,中景坡岸 · 淡树,前景垂柳 · 岸石",
        "linked_scene_id": None,
        "use_slimsam": True,
        "framing": "pingyuan",
    },
]


def main() -> None:
    force = "--force" in sys.argv
    for item in SHOWCASES:
        img = item["image"]
        if not img.exists():
            print(f"[SKIP] Missing raw image: {img}")
            continue
        manifest_file = ASSETS_DIR / "teammate" / item["scene_id"] / "manifest.json"
        if manifest_file.exists() and not force:
            print(f"[SKIP] Already baked: {item['scene_id']} (use --force to re-bake)")
            continue
        print(f"\n=== Baking teammate showcase: {item['scene_id']} ({img.name}) ===")
        manifest = run_teammate_pipeline(
            scene_id=item["scene_id"],
            image_path=img,
            title=item["title"],
            subtitle=item["subtitle"],
            captions=item["captions"],
            linked_scene_id=item["linked_scene_id"],
            use_slimsam=item["use_slimsam"],
            framing=item["framing"],
        )
        print(
            f"[DONE] {manifest['id']} | {manifest['width']}x{manifest['height']} | "
            f"regions={manifest['regionsCount']} | SlimSAM={manifest['useSlimSAM']} "
            f"(objects={manifest['objectsCount']}, moves={len(manifest['objectMoves'])}) | "
            f"{manifest['elapsedSec']}s"
        )


if __name__ == "__main__":
    main()
