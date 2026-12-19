"""
One-Command Fast Mirror Downloader for Guofeng Scroll 3D v8
===========================================================
Downloads all v8 core models automatically (resumable, China-mirror friendly via ModelScope):
  1. Marigold Depth v1.1 FP16 (`prs-eth/marigold-depth-v1-1`, ~2.6 GB)
  2. Depth Anything 3 Monocular Large (`depth-anything/DA3MONO-LARGE`, ~1.3 GB)
  3. SDXL-Inpainting 1.0 FP16 (`AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1`, ~6.9 GB)
  4. LaMa `big-lama.pt` (~206 MB) + Real-ESRGAN `RealESRGAN_x2plus.pth` (~67 MB)
  5. Fine-tuned CLPD SegFormer-B5 (`v5.0-weights` GitHub Release — 14-class Chinese landscape parser)

Usage:
  python scripts/download_models.py          # Download all v8 core models (~11.4 GB total)
  python scripts/download_models.py --lite   # Download lightweight v5/v6 fallback models (DAV2-L + SD1.5)
  python scripts/download_models.py --all    # Download v8 core + legacy/research models (DAV2-L / DepthPro / SAM)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def _ms(repo: str, rel_path: str) -> str:
    return f"https://modelscope.cn/models/{repo}/resolve/master/{rel_path}"


def _v8_entries() -> List[Tuple[Path, str, int, bool]]:
    entries: List[Tuple[Path, str, int, bool]] = [
        # 1. DA3MONO-Large (1.34 GB)
        (MODELS_DIR / "da3mono-large" / "config.json", _ms("depth-anything/DA3MONO-LARGE", "config.json"), 200, True),
        (
            MODELS_DIR / "da3mono-large" / "model.safetensors",
            _ms("depth-anything/DA3MONO-LARGE", "model.safetensors"),
            1_200_000_000,
            True,
        ),
        # 2. Marigold Depth v1.1 FP16 (~2.58 GB)
        (MODELS_DIR / "marigold-depth-v1-1" / "model_index.json", _ms("prs-eth/marigold-depth-v1-1", "model_index.json"), 200, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "scheduler" / "scheduler_config.json", _ms("prs-eth/marigold-depth-v1-1", "scheduler/scheduler_config.json"), 100, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "text_encoder" / "config.json", _ms("prs-eth/marigold-depth-v1-1", "text_encoder/config.json"), 200, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "text_encoder" / "model.fp16.safetensors", _ms("prs-eth/marigold-depth-v1-1", "text_encoder/model.fp16.safetensors"), 500_000_000, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "tokenizer" / "merges.txt", _ms("prs-eth/marigold-depth-v1-1", "tokenizer/merges.txt"), 100_000, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "tokenizer" / "special_tokens_map.json", _ms("prs-eth/marigold-depth-v1-1", "tokenizer/special_tokens_map.json"), 100, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "tokenizer" / "tokenizer_config.json", _ms("prs-eth/marigold-depth-v1-1", "tokenizer/tokenizer_config.json"), 100, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "tokenizer" / "vocab.json", _ms("prs-eth/marigold-depth-v1-1", "tokenizer/vocab.json"), 500_000, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "unet" / "config.json", _ms("prs-eth/marigold-depth-v1-1", "unet/config.json"), 200, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "unet" / "diffusion_pytorch_model.fp16.safetensors", _ms("prs-eth/marigold-depth-v1-1", "unet/diffusion_pytorch_model.fp16.safetensors"), 1_500_000_000, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "vae" / "config.json", _ms("prs-eth/marigold-depth-v1-1", "vae/config.json"), 200, True),
        (MODELS_DIR / "marigold-depth-v1-1" / "vae" / "diffusion_pytorch_model.fp16.safetensors", _ms("prs-eth/marigold-depth-v1-1", "vae/diffusion_pytorch_model.fp16.safetensors"), 140_000_000, True),
        # 3. SDXL-Inpainting 1.0 FP16 (~6.94 GB)
        (MODELS_DIR / "sdxl-inpaint" / "model_index.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "model_index.json"), 200, True),
        (MODELS_DIR / "sdxl-inpaint" / "scheduler" / "scheduler_config.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "scheduler/scheduler_config.json"), 100, True),
        (MODELS_DIR / "sdxl-inpaint" / "text_encoder" / "config.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "text_encoder/config.json"), 200, True),
        (MODELS_DIR / "sdxl-inpaint" / "text_encoder" / "model.fp16.safetensors", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "text_encoder/model.fp16.safetensors"), 200_000_000, True),
        (MODELS_DIR / "sdxl-inpaint" / "text_encoder_2" / "config.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "text_encoder_2/config.json"), 200, True),
        (MODELS_DIR / "sdxl-inpaint" / "text_encoder_2" / "model.fp16.safetensors", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "text_encoder_2/model.fp16.safetensors"), 1_200_000_000, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer" / "merges.txt", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer/merges.txt"), 100_000, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer" / "special_tokens_map.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer/special_tokens_map.json"), 100, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer" / "tokenizer_config.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer/tokenizer_config.json"), 100, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer" / "vocab.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer/vocab.json"), 500_000, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer_2" / "merges.txt", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer_2/merges.txt"), 100_000, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer_2" / "special_tokens_map.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer_2/special_tokens_map.json"), 100, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer_2" / "tokenizer_config.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer_2/tokenizer_config.json"), 100, True),
        (MODELS_DIR / "sdxl-inpaint" / "tokenizer_2" / "vocab.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "tokenizer_2/vocab.json"), 500_000, True),
        (MODELS_DIR / "sdxl-inpaint" / "unet" / "config.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "unet/config.json"), 200, True),
        (MODELS_DIR / "sdxl-inpaint" / "unet" / "diffusion_pytorch_model.fp16.safetensors", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "unet/diffusion_pytorch_model.fp16.safetensors"), 4_800_000_000, True),
        (MODELS_DIR / "sdxl-inpaint" / "vae" / "config.json", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "vae/config.json"), 200, True),
        (MODELS_DIR / "sdxl-inpaint" / "vae" / "diffusion_pytorch_model.fp16.safetensors", _ms("AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1", "vae/diffusion_pytorch_model.fp16.safetensors"), 140_000_000, True),
        # 4. LaMa + Real-ESRGAN
        (MODELS_DIR / "big-lama.pt", _ms("seaair/big-lama", "big-lama.pt"), 180_000_000, True),
        (
            MODELS_DIR / "RealESRGAN_x2plus.pth",
            "https://hf-mirror.com/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth",
            50_000_000,
            True,
        ),
    ]
    return entries


LITE_DOWNLOADS: List[Tuple[Path, str, int, bool]] = [
    (MODELS_DIR / "depth-anything-v2-large" / "config.json", _ms("depth-anything/Depth-Anything-V2-Large-hf", "config.json"), 500, True),
    (MODELS_DIR / "depth-anything-v2-large" / "preprocessor_config.json", _ms("depth-anything/Depth-Anything-V2-Large-hf", "preprocessor_config.json"), 300, True),
    (MODELS_DIR / "depth-anything-v2-large" / "model.safetensors", _ms("depth-anything/Depth-Anything-V2-Large-hf", "model.safetensors"), 1_200_000_000, True),
    (MODELS_DIR / "big-lama.pt", _ms("seaair/big-lama", "big-lama.pt"), 180_000_000, True),
    (MODELS_DIR / "RealESRGAN_x2plus.pth", "https://hf-mirror.com/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth", 50_000_000, True),
]

OPTIONAL_DOWNLOADS: List[Tuple[Path, str, int, bool]] = [
    (MODELS_DIR / "depth-pro" / "config.json", _ms("apple/DepthPro-hf", "config.json"), 500, True),
    (MODELS_DIR / "depth-pro" / "preprocessor_config.json", _ms("apple/DepthPro-hf", "preprocessor_config.json"), 100, True),
    (MODELS_DIR / "depth-pro" / "model.safetensors", _ms("apple/DepthPro-hf", "model.safetensors"), 1_500_000_000, True),
    (MODELS_DIR / "sam-vit-base" / "config.json", _ms("facebook/sam-vit-base", "config.json"), 500, True),
    (MODELS_DIR / "sam-vit-base" / "preprocessor_config.json", _ms("facebook/sam-vit-base", "preprocessor_config.json"), 100, True),
    (MODELS_DIR / "sam-vit-base" / "model.safetensors", _ms("facebook/sam-vit-base", "model.safetensors"), 300_000_000, True),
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
        cmd = [curl_bin, "-L", "-C", "-", "--fail", "--max-time", "1800", "-o", str(dest), url]
        env = None
        if bypass_proxy:
            env = dict(os.environ)
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                env.pop(k, None)
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size >= min_bytes:
            print(f"[DONE] {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            return
        print(f"[WARN] curl failed (rc={res.returncode}), trying Python urllib...")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if bypass_proxy else urllib.request.build_opener()
    req = urllib.request.Request(url, headers={"User-Agent": "GuofengScroll3D/8.0"})
    with opener.open(req, timeout=300) as resp, open(dest, "wb") as f:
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
        _download_file(zip_path, CLPD_RELEASE_URL, 300_000_000, bypass_proxy=False)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ckpt_dir)
        zip_path.unlink(missing_ok=True)
        print(f"[DONE] Extracted fine-tuned CLPD SegFormer-B5 weights -> {ckpt_dir.relative_to(ROOT)}")
    except Exception as exc:
        print(
            f"[WARN] Could not auto-download clpd-segformer-b5.zip from GitHub Release ({exc}).\n"
            f"       Download manually from {CLPD_RELEASE_URL} into models/clpd-segformer-b5/ "
            f"(or retrain via python scripts/train_clpd_segformer.py)."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Guofeng Scroll 3D v8 model weights.")
    ap.add_argument("--lite", action="store_true", help="Download lightweight fallback models only (DAV2-L + LaMa + ESRGAN).")
    ap.add_argument("--all", action="store_true", help="Download v8 core + legacy/research models (DAV2-L / DepthPro / SAM).")
    args = ap.parse_args()

    items: List[Tuple[Path, str, int, bool]] = list(LITE_DOWNLOADS) if args.lite else _v8_entries()
    if args.all:
        items.extend(LITE_DOWNLOADS)
        items.extend(OPTIONAL_DOWNLOADS)

    seen = set()
    for dest, url, min_bytes, bypass_proxy in items:
        if dest in seen:
            continue
        seen.add(dest)
        _download_file(dest, url, min_bytes, bypass_proxy=bypass_proxy)

    _download_clpd_weights()
    print("\nAll v8 models are ready! Next run: python scripts/bake_v8_all.py")


if __name__ == "__main__":
    main()
