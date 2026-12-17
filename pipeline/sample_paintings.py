from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

from .config import ASSETS_DIR

logger = logging.getLogger(__name__)

RAW_DIR = ASSETS_DIR / "raw"

# Public-domain museum masterpiece URLs (Wikimedia Commons)
SAMPLE_SPECS: List[Dict] = [
    {
        "id": "qianli_jiangshan",
        "title": "千里江山图 · 青绿重彩",
        "subtitle": "北宋 · 王希孟（局部）｜层峦叠嶂与长桥烟波",
        "style": "blue-green",
        "urls": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/A_Thousand_Li_of_Rivers_and_Mountains_section.jpg/1600px-A_Thousand_Li_of_Rivers_and_Mountains_section.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/thumb/6/63/Wang_Ximeng_-_A_Thousand_Li_of_Rivers_and_Mountains_%28detail%29.jpg/1600px-Wang_Ximeng_-_A_Thousand_Li_of_Rivers_and_Mountains_%28detail%29.jpg",
        ],
    },
    {
        "id": "fuchun_shanjv",
        "title": "富春山居图 · 水墨留白",
        "subtitle": "元 · 黄公望（局部）｜枯墨披麻皴与平远烟江",
        "style": "ink-wash",
        "urls": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Dwelling_in_the_Fuchun_Mountains_%28The_Master_Wuyong_Scroll%29_detail.jpg/1600px-Dwelling_in_the_Fuchun_Mountains_%28The_Master_Wuyong_Scroll%29_detail.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/thumb/5/53/Huang_Gongwang_-_Dwelling_in_the_Fuchun_Mountains.jpg/1600px-Huang_Gongwang_-_Dwelling_in_the_Fuchun_Mountains.jpg",
        ],
    },
]


def _fbm_1d(x: np.ndarray, seed: int, octaves: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros_like(x, dtype=np.float32)
    amp = 1.0
    freq = 1.0
    for _ in range(octaves):
        phase = rng.uniform(0, 2 * np.pi)
        out += amp * np.sin(x * freq * 2 * np.pi + phase)
        amp *= 0.52
        freq *= 2.05
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def _generate_procedural_guofeng(style: str = "blue-green", width: int = 1440, height: int = 900) -> np.ndarray:
    """
    Generate an artistic multi-layered Chinese landscape painting (blue-green or ink-wash)
    with xuan-paper grain, mineral pigments, pine silhouettes, pavilion, boat, and mist
    so the pipeline & 3D demo work beautifully even completely offline.
    """
    rng = np.random.default_rng(101 if style == "blue-green" else 202)
    x_norm = np.linspace(0.0, 1.0, width, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    y_norm = yy / height

    # 1. Aged Xuan paper / silk base
    if style == "blue-green":
        base_top = np.array([228, 212, 180], dtype=np.float32)
        base_bot = np.array([208, 190, 156], dtype=np.float32)
    else:
        base_top = np.array([236, 229, 214], dtype=np.float32)
        base_bot = np.array([224, 215, 196], dtype=np.float32)

    canvas = base_top[None, None, :] * (1.0 - y_norm[..., None]) + base_bot[None, None, :] * y_norm[..., None]
    # Paper fiber grain
    noise = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    fiber = cv2.GaussianBlur(noise, (0, 0), sigmaX=7.0, sigmaY=0.9) * 5.0 + cv2.GaussianBlur(noise, (0, 0), sigmaX=1.2, sigmaY=1.2) * 4.0
    canvas = np.clip(canvas + fiber[..., None], 0, 255)

    # 2. Calm river water basin in lower-mid section
    water_y0 = int(height * 0.56)
    water_y1 = int(height * 0.88)
    water_band = np.clip((yy - water_y0) / 40.0, 0.0, 1.0) * np.clip((water_y1 - yy) / 50.0, 0.0, 1.0)
    water_tint = np.array([182, 195, 185], dtype=np.float32) if style == "blue-green" else np.array([226, 222, 210], dtype=np.float32)
    canvas = canvas * (1.0 - 0.35 * water_band[..., None]) + water_tint[None, None, :] * (0.35 * water_band[..., None])

    # 3. Layered mountain ranges (far -> mid-far -> mid-near -> near)
    if style == "blue-green":
        ranges = [
            # (base_y, amp, seed, top_color, bot_color, outline_color, mist_alpha)
            (0.42, 0.24, 11, np.array([128, 152, 150]), np.array([210, 198, 174]), np.array([88, 108, 106]), 0.48),
            (0.54, 0.27, 23, np.array([62, 118, 114]), np.array([186, 162, 118]), np.array([38, 62, 58]), 0.30),
            (0.66, 0.25, 37, np.array([36, 92, 82]), np.array([162, 132, 86]), np.array([24, 38, 34]), 0.16),
            (0.84, 0.17, 53, np.array([28, 66, 56]), np.array([118, 92, 60]), np.array([20, 26, 24]), 0.04),
        ]
    else:
        ranges = [
            (0.40, 0.22, 17, np.array([162, 162, 156]), np.array([228, 222, 210]), np.array([124, 124, 118]), 0.55),
            (0.55, 0.25, 29, np.array([112, 114, 110]), np.array([210, 204, 192]), np.array([76, 78, 76]), 0.34),
            (0.69, 0.22, 41, np.array([70, 74, 72]), np.array([180, 174, 162]), np.array([42, 44, 44]), 0.18),
            (0.85, 0.16, 61, np.array([40, 44, 42]), np.array([128, 122, 112]), np.array([24, 26, 26]), 0.05),
        ]

    # Brushstroke cunfa texture (披麻皴 / 斧劈皴)
    cun_noise = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    cun = cv2.GaussianBlur(cun_noise, (0, 0), sigmaX=1.2, sigmaY=8.0)
    cun = cun / (np.std(cun) + 1e-6)

    for idx, (base_y, amp, seed, c_top, c_bot, c_out, mist_a) in enumerate(ranges):
        profile = _fbm_1d(x_norm, seed=seed, octaves=6)
        # Create dramatic valley opening on right/left for composition
        valley = 1.0 - 0.55 * np.exp(-((x_norm - (0.62 if idx % 2 == 0 else 0.35)) / 0.22) ** 2)
        ridge_y = (base_y - amp * profile * valley) * height

        mask = (yy >= ridge_y[None, :]).astype(np.float32)
        dist_from_ridge = np.maximum(0.0, (yy - ridge_y[None, :]) / (height * 0.24))
        grad_t = np.clip(dist_from_ridge, 0.0, 1.0)

        # Mineral pigment gradient + cunfa ink texture
        col = c_top[None, None, :] * (1.0 - grad_t[..., None]) + c_bot[None, None, :] * grad_t[..., None]
        stroke_mod = (1.0 + 0.14 * np.clip(cun, -1.8, 1.8))[..., None]
        col = np.clip(col * stroke_mod, 0, 255)

        # Crisp ink contour along ridge crest
        ridge_edge = np.exp(-((yy - ridge_y[None, :]) / 3.2) ** 2)
        col = col * (1.0 - 0.65 * ridge_edge[..., None]) + c_out[None, None, :] * (0.65 * ridge_edge[..., None])

        # Soft mist fade near base of each range
        mist_fade = np.clip((dist_from_ridge - 0.58) / 0.55, 0.0, 1.0) * mist_a
        layer_alpha = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.2) * (1.0 - mist_fade)
        canvas = canvas * (1.0 - layer_alpha[..., None]) + col * layer_alpha[..., None]

        # Midground pavilion on layer 2
        if idx == 2:
            px = int(width * 0.29)
            py = int(ridge_y[px]) - 6
            _draw_pavilion(canvas, px, py, scale=1.05, style=style)

        # Small lone fishing boat on water between layer 2 and 3
        if idx == 2:
            _draw_boat(canvas, int(width * 0.62), int(height * 0.72), style=style)

        # Foreground pine trees on layer 3
        if idx == 3:
            for tx_ratio, sc in ((0.14, 1.35), (0.21, 0.95), (0.82, 1.45), (0.89, 1.05)):
                tx = int(width * tx_ratio)
                ty = int(ridge_y[tx]) + 10
                _draw_pine(canvas, tx, ty, scale=sc, style=style, seed=tx)

    # 4. Subtle red seal stamp (朱砂印章) in upper-right corner
    _draw_seal(canvas, int(width * 0.92), int(height * 0.12), size=34)

    return np.clip(canvas, 0, 255).astype(np.uint8)


def _draw_pavilion(canvas: np.ndarray, cx: int, cy: int, scale: float, style: str) -> None:
    roof_col = (54, 62, 68) if style == "ink-wash" else (42, 66, 72)
    pillar_col = (118, 62, 46) if style == "blue-green" else (62, 56, 52)
    w = int(58 * scale)
    h = int(34 * scale)
    # Pillars
    for dx in (-w // 3, 0, w // 3):
        cv2.line(canvas, (cx + dx, cy - h), (cx + dx, cy + 4), pillar_col, max(2, int(3 * scale)), cv2.LINE_AA)
    # Platform
    cv2.rectangle(canvas, (cx - w // 2, cy), (cx + w // 2, cy + int(8 * scale)), (82, 74, 64), -1)
    # Swept eaves roof
    pts = np.array(
        [
            [cx - int(w * 0.78), cy - h + 4],
            [cx - int(w * 0.35), cy - int(h * 1.45)],
            [cx, cy - int(h * 1.85)],
            [cx + int(w * 0.35), cy - int(h * 1.45)],
            [cx + int(w * 0.78), cy - h + 4],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts], roof_col, cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (26, 30, 32), 2, cv2.LINE_AA)


def _draw_boat(canvas: np.ndarray, cx: int, cy: int, style: str) -> None:
    ink = (42, 46, 48) if style == "ink-wash" else (58, 48, 38)
    pts = np.array(
        [[cx - 34, cy], [cx - 18, cy + 8], [cx + 22, cy + 8], [cx + 38, cy - 3], [cx + 16, cy + 2], [cx - 22, cy + 2]],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts], ink, cv2.LINE_AA)
    # Canopy & fisherman silhouette
    cv2.ellipse(canvas, (cx - 2, cy), (12, 8), 0, 180, 360, (120, 108, 92), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx + 15, cy - 9), 4, ink, -1, cv2.LINE_AA)
    cv2.line(canvas, (cx + 15, cy - 5), (cx + 28, cy + 12), ink, 1, cv2.LINE_AA)


def _draw_pine(canvas: np.ndarray, bx: int, by: int, scale: float, style: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    trunk_col = (46, 38, 32) if style == "blue-green" else (34, 36, 36)
    leaf_col = (24, 58, 44) if style == "blue-green" else (30, 36, 34)
    h = int(125 * scale)
    # Curved trunk
    pts = []
    for t in np.linspace(0.0, 1.0, 9):
        px = int(bx + np.sin(t * 3.1 + seed) * 14 * scale)
        py = int(by - t * h)
        pts.append([px, py])
    for i in range(len(pts) - 1):
        thick = max(2, int((7 - i * 0.6) * scale))
        cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), trunk_col, thick, cv2.LINE_AA)

    # Layered pine needle clusters (松针伞盖)
    for idx in (4, 5, 6, 7, 8):
        cx, cy = pts[idx]
        for side in (-1, 1):
            fx = cx + int(side * rng.uniform(14, 42) * scale)
            fy = cy + int(rng.uniform(-10, 8) * scale)
            cv2.line(canvas, (cx, cy), (fx, fy), trunk_col, max(1, int(2 * scale)), cv2.LINE_AA)
            for _ in range(7):
                ox = fx + int(rng.uniform(-22, 22) * scale)
                oy = fy + int(rng.uniform(-8, 8) * scale)
                rx = int(rng.uniform(12, 24) * scale)
                ry = int(rng.uniform(5, 9) * scale)
                cv2.ellipse(canvas, (ox, oy), (rx, ry), 0, 0, 360, leaf_col, -1, cv2.LINE_AA)


def _draw_seal(canvas: np.ndarray, cx: int, cy: int, size: int = 34) -> None:
    half = size // 2
    seal_red = (178, 48, 42)
    cv2.rectangle(canvas, (cx - half, cy - half), (cx + half, cy + half), seal_red, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (cx - half + 4, cy - half + 4), (cx + half - 4, cy + half - 4), seal_red, -1)
    # Stylized white seal-script strokes inside
    paper = (232, 224, 206)
    cv2.line(canvas, (cx - 6, cy - 8), (cx + 6, cy - 8), paper, 2)
    cv2.line(canvas, (cx, cy - 8), (cx, cy + 9), paper, 2)
    cv2.line(canvas, (cx - 7, cy + 1), (cx + 7, cy + 1), paper, 2)
    cv2.line(canvas, (cx - 6, cy + 9), (cx + 6, cy + 9), paper, 2)


def ensure_sample_paintings(prefer_download: bool = True) -> List[Dict]:
    """
    Ensure 2 complementary Chinese landscape samples exist in assets/raw/:
      1. qianli_jiangshan (Blue-green mineral pigment)
      2. fuchun_shanjv    (Ink-wash & blank space)
    Tries downloading public-domain Wikimedia masterpiece crops first, falling back
    cleanly to high-detail procedural Guofeng scrolls if offline.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ready: List[Dict] = []

    for spec in SAMPLE_SPECS:
        out_path = RAW_DIR / f"{spec['id']}.jpg"
        if not out_path.exists() or out_path.stat().st_size < 20_000:
            downloaded = False
            if prefer_download:
                for url in spec["urls"]:
                    try:
                        logger.info("Fetching public-domain sample: %s", url)
                        req = urllib.request.Request(
                            url,
                            headers={"User-Agent": "GuofengScroll3D/1.0 (academic image-processing project)"},
                        )
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            data = resp.read()
                        if len(data) > 30_000:
                            out_path.write_bytes(data)
                            # Verify readable image
                            with Image.open(out_path) as im:
                                im.verify()
                            downloaded = True
                            logger.info("Downloaded %s (%d KB)", out_path.name, len(data) // 1024)
                            break
                    except Exception as exc:
                        logger.warning("Download failed (%s): %s", url, exc)
                        out_path.unlink(missing_ok=True)

            if not downloaded:
                logger.info("Generating procedural Guofeng sample: %s", spec["id"])
                rgb = _generate_procedural_guofeng(style=spec["style"])
                Image.fromarray(rgb).save(out_path, quality=94, subsampling=0)

        item = dict(spec)
        item["path"] = out_path
        ready.append(item)

    return ready
