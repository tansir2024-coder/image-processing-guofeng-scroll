"""Fast mirror downloader for Depth Anything V2 Base, LaMa (big-lama), and Real-ESRGAN x2."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

DOWNLOADS = [
    (
        MODELS_DIR / "depth-anything-v2-large" / "config.json",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Large-hf/resolve/master/config.json",
        500,
    ),
    (
        MODELS_DIR / "depth-anything-v2-large" / "preprocessor_config.json",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Large-hf/resolve/master/preprocessor_config.json",
        300,
    ),
    (
        MODELS_DIR / "depth-anything-v2-large" / "model.safetensors",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Large-hf/resolve/master/model.safetensors",
        1_200_000_000,
    ),
    (
        MODELS_DIR / "depth-anything-v2-base" / "config.json",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Base-hf/resolve/master/config.json",
        500,
    ),
    (
        MODELS_DIR / "depth-anything-v2-base" / "preprocessor_config.json",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Base-hf/resolve/master/preprocessor_config.json",
        300,
    ),
    (
        MODELS_DIR / "depth-anything-v2-base" / "model.safetensors",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Base-hf/resolve/master/model.safetensors",
        350_000_000,
    ),
    (
        MODELS_DIR / "big-lama.pt",
        "https://modelscope.cn/models/seaair/big-lama/resolve/master/big-lama.pt",
        180_000_000,
    ),
    (
        MODELS_DIR / "RealESRGAN_x2plus.pth",
        "https://hf-mirror.com/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth",
        50_000_000,
    ),
    (
        MODELS_DIR / "depth-pro" / "config.json",
        "https://modelscope.cn/models/apple/DepthPro-hf/resolve/master/config.json",
        500,
    ),
    (
        MODELS_DIR / "depth-pro" / "preprocessor_config.json",
        "https://modelscope.cn/models/apple/DepthPro-hf/resolve/master/preprocessor_config.json",
        100,
    ),
    (
        MODELS_DIR / "depth-pro" / "model.safetensors",
        "https://modelscope.cn/models/apple/DepthPro-hf/resolve/master/model.safetensors",
        1_500_000_000,
    ),
    (
        MODELS_DIR / "sam-vit-base" / "config.json",
        "https://modelscope.cn/models/facebook/sam-vit-base/resolve/master/config.json",
        500,
    ),
    (
        MODELS_DIR / "sam-vit-base" / "preprocessor_config.json",
        "https://modelscope.cn/models/facebook/sam-vit-base/resolve/master/preprocessor_config.json",
        100,
    ),
    (
        MODELS_DIR / "sam-vit-base" / "model.safetensors",
        "https://modelscope.cn/models/facebook/sam-vit-base/resolve/master/model.safetensors",
        300_000_000,
    ),
]


def main() -> None:
    # Bypass local proxy for direct China mirrors (ModelScope & hf-mirror)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for dest, url, min_bytes in DOWNLOADS:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size >= min_bytes:
            print(f"[SKIP] {dest.relative_to(ROOT)} ({dest.stat().st_size // (1024*1024)} MB)")
            continue
        print(f"[GET ] {dest.relative_to(ROOT)} <- {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "GuofengScroll3D/1.0"})
        with opener.open(req, timeout=120) as resp, open(dest, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        print(f"[DONE] {dest.name} ({dest.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
