from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Dict, List

from PIL import Image

from .config import ASSETS_DIR

Image.MAX_IMAGE_PIXELS = None
logger = logging.getLogger(__name__)

RAW_DIR = ASSETS_DIR / "raw"

# Authentic ultra-high-resolution museum public-domain scans (Wikimedia Commons)
SAMPLE_SPECS: List[Dict] = [
    {
        "id": "qianli_jiangshan_bridge",
        "filename": "qianli_bridge_uhd.jpg",
        "title": "千里江山图 · 长桥青绿长卷",
        "subtitle": "北宋 · 王希孟（7496×1600 极高清横卷｜多分区流式加载）",
        "style": "blue-green",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/43/Wang_Ximeng_-_A_Thousand_Li_of_River_%28Bridge%29.jpg",
    },
    {
        "id": "xishan_xinglv",
        "filename": "xishan_xinglv_uhd.jpg",
        "title": "溪山行旅图 · 高远水墨巨轴",
        "subtitle": "北宋 · 范宽（2809×5633 极高清立轴｜多分区流式加载）",
        "style": "ink-wash",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/c2/Fan_Kuan_-_Travelers_Among_Mountains_and_Streams_-_Google_Art_Project.jpg",
    },
    {
        "id": "zaochun_tu",
        "filename": "zaochun_tu_uhd.jpg",
        "title": "早春图 · 三远烟壑云林",
        "subtitle": "北宋 · 郭熙（4272×6240 极高清立轴｜原生超清流式）",
        "style": "ink-wash",
        "url": "https://upload.wikimedia.org/wikipedia/commons/d/d8/Guo_Xi_-_Early_Spring%2C_upscaled%2C_color-corrected.jpg",
    },
    {
        "id": "shenzhou_pavilion",
        "filename": "shenzhou_pavilion_uhd.jpg",
        "title": "亭柳图 · 湖亭垂柳对照（队友联合）",
        "subtitle": "明 · 沈周（3840×2531 水墨留白湖景｜含队友 guhua-stereo 联合对照）",
        "style": "ink-wash",
        "url": "https://raw.githubusercontent.com/tpuyoung123/guhua-stereo-viewer/main/assets/raw/shenzhou_pavilion.jpg",
    },
]


def ensure_sample_paintings() -> List[Dict]:
    """Ensure all 3 authentic ultra-HD museum masterpiece scans exist in assets/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ready: List[Dict] = []

    for spec in SAMPLE_SPECS:
        out_path = RAW_DIR / spec["filename"]
        if not out_path.exists() or out_path.stat().st_size < 100_000:
            logger.info("Downloading authentic ultra-HD scan: %s ...", spec["title"])
            req = urllib.request.Request(
                spec["url"],
                headers={
                    "User-Agent": "GuofengScroll3D/2.0 (https://github.com/tansir2024-coder/image-processing-guofeng-scroll)"
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                out_path.write_bytes(resp.read())
            with Image.open(out_path) as im:
                im.verify()
            logger.info("Saved %s (%d KB)", out_path.name, out_path.stat().st_size // 1024)

        item = dict(spec)
        item["path"] = out_path
        ready.append(item)
    return ready
