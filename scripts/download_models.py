"""
One-Command Fast Mirror Downloader for Guofeng Scroll 3D v5
===========================================================
Downloads all 5 core v5 models automatically (resumable, China-mirror friendly):
  1. Depth-Anything-V2-Large (ModelScope)
  2. LaMa `big-lama.pt` (ModelScope)
  3. Real-ESRGAN `RealESRGAN_x2plus.pth` (hf-mirror)
  4. Stable Diffusion 1.5 FP16 (hf-mirror — for angle-bounded narrow-band & local texture generation)
  5. Fine-tuned CLPD SegFormer-B5 (`v5.0-weights` GitHub Release — 14-class Chinese landscape parser!)

Usage:
  python scripts/download_models.py          # Download lean v5 core models (~3.7 GB total)
  python scripts/download_models.py --all    # Also download optional research models (DepthPro / SAM)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

CORE_DOWNLOADS: List[Tuple[Path, str, int, bool]] = [
    # (dest, url, min_bytes, bypass_proxy)
    (
        MODELS_DIR / "depth-anything-v2-large" / "config.json",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Large-hf/resolve/master/config.json",
        500,
        True,
    ),
    (
        MODELS_DIR / "depth-anything-v2-large" / "preprocessor_config.json",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Large-hf/resolve/master/preprocessor_config.json",
        300,
        True,
    ),
    (
        MODELS_DIR / "depth-anything-v2-large" / "model.safetensors",
        "https://modelscope.cn/models/depth-anything/Depth-Anything-V2-Large-hf/resolve/master/model.safetensors",
        1_200_000_000,
        True,
    ),
    (
        MODELS_DIR / "big-lama.pt",
        "https://modelscope.cn/models/seaair/big-lama/resolve/master/big-lama.pt",
        180_000_000,
        True,
    ),
    (
        MODELS_DIR / "RealESRGAN_x2plus.pth",
        "https://hf-mirror.com/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth",
        50_000_000,
        True,
    ),
    # SD 1.5 FP16 (narrow-band generative inpainting + preprocessing local HF texture refinement)
    (
        MODELS_DIR / "sd15" / "model_index.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/model_index.json",
        200,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "scheduler" / "scheduler_config.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/scheduler/scheduler_config.json",
        100,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "tokenizer" / "merges.txt",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/tokenizer/merges.txt",
        100_000,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "tokenizer" / "special_tokens_map.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/tokenizer/special_tokens_map.json",
        100,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "tokenizer" / "tokenizer_config.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/tokenizer/tokenizer_config.json",
        100,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "tokenizer" / "vocab.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/tokenizer/vocab.json",
        500_000,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "text_encoder" / "config.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/text_encoder/config.json",
        200,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "text_encoder" / "model.fp16.safetensors",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/text_encoder/model.fp16.safetensors",
        200_000_000,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "vae" / "config.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/vae/config.json",
        200,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "vae" / "diffusion_pytorch_model.fp16.safetensors",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/vae/diffusion_pytorch_model.fp16.safetensors",
        140_000_000,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "unet" / "config.json",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/unet/config.json",
        200,
        True,
    ),
    (
        MODELS_DIR / "sd15" / "unet" / "diffusion_pytorch_model.fp16.safetensors",
        "https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/unet/diffusion_pytorch_model.fp16.safetensors",
        1_600_000_000,
        True,
    ),
]

OPTIONAL_DOWNLOADS: List[Tuple[Path, str, int, bool]] = [
    (
        MODELS_DIR / "depth-pro" / "config.json",
        "https://modelscope.cn/models/apple/DepthPro-hf/resolve/master/config.json",
        500,
        True,
    ),
    (
        MODELS_DIR / "depth-pro" / "preprocessor_config.json",
        "https://modelscope.cn/models/apple/DepthPro-hf/resolve/master/preprocessor_config.json",
        100,
        True,
    ),
    (
        MODELS_DIR / "depth-pro" / "model.safetensors",
        "https://modelscope.cn/models/apple/DepthPro-hf/resolve/master/model.safetensors",
        1_500_000_000,
        True,
    ),
    (
        MODELS_DIR / "sam-vit-base" / "config.json",
        "https://modelscope.cn/models/facebook/sam-vit-base/resolve/master/config.json",
        500,
        True,
    ),
    (
        MODELS_DIR / "sam-vit-base" / "preprocessor_config.json",
        "https://modelscope.cn/models/facebook/sam-vit-base/resolve/master/preprocessor_config.json",
        100,
        True,
    ),
    (
        MODELS_DIR / "sam-vit-base" / "model.safetensors",
        "https://modelscope.cn/models/facebook/sam-vit-base/resolve/master/model.safetensors",
        300_000_000,
        True,
    ),
]

CLPD_RELEASE_URL = (
    "https://github.com/tansir2024-coder/image-processing-guofeng-scroll/releases/download/"
    "v5.0-weights/clpd-segformer-b5.zip"
)


def _download_file(dest: Path, url: str, min_bytes: int, bypass_proxy: bool = True) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.relative_to(ROOT)} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return

    print(f"[GET ] {dest.relative_to(ROOT)} <- {url}")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        cmd = [curl_bin, "-L", "-C", "-", "--fail", "--max-time", "1200", "-o", str(dest), url]
        env = None
        if bypass_proxy:
            import os

            env = dict(os.environ)
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                env.pop(k, None)
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size >= min_bytes:
            print(f"[DONE] {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            return
        print(f"[WARN] curl failed (rc={res.returncode}), trying Python urllib...")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if bypass_proxy else urllib.request.build_opener()
    req = urllib.request.Request(url, headers={"User-Agent": "GuofengScroll3D/5.0"})
    with opener.open(req, timeout=180) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    print(f"[DONE] {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def _download_clpd_weights() -> None:
    ckpt_dir = MODELS_DIR / "clpd-segformer-b5"
    ckpt_file = ckpt_dir / "model.safetensors"
    if ckpt_file.exists() and ckpt_file.stat().st_size >= 300_000_000:
        print(f"[SKIP] {ckpt_file.relative_to(ROOT)} ({ckpt_file.stat().st_size / (1024 * 1024):.1f} MB)")
        return

    zip_path = MODELS_DIR / "clpd-segformer-b5.zip"
    try:
        # Use default environment (keeps proxy if user needs it for github.com!)
        _download_file(zip_path, CLPD_RELEASE_URL, 300_000_000, bypass_proxy=False)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ckpt_dir)
        zip_path.unlink(missing_ok=True)
        print(f"[DONE] Extracted fine-tuned CLPD SegFormer-B5 weights -> {ckpt_dir.relative_to(ROOT)}")
    except Exception as exc:
        print(
            f"[WARN] Could not auto-download clpd-segformer-b5.zip from GitHub Release ({exc}).\n"
            f"       You can download it manually from:\n"
            f"       {CLPD_RELEASE_URL}\n"
            f"       and unzip into models/clpd-segformer-b5/ (or retrain via python scripts/train_clpd_segformer.py)."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Guofeng Scroll 3D v5 model weights.")
    ap.add_argument("--all", action="store_true", help="Also download optional research models (DepthPro & SAM).")
    args = ap.parse_args()

    items = list(CORE_DOWNLOADS)
    if args.all:
        items.extend(OPTIONAL_DOWNLOADS)

    for dest, url, min_bytes, bypass_proxy in items:
        _download_file(dest, url, min_bytes, bypass_proxy=bypass_proxy)

    _download_clpd_weights()
    print("\nAll v5 core models are ready! Next run: python scripts/build_samples.py")


if __name__ == "__main__":
    main()
