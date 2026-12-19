"""
Deploy & run teammate's `guhua-stereo-viewer` pipeline (commit 0dfdd0e) natively inside our app.
Runs genuine `third_party.guhua_stereo` stages:
  1. DAV2-Large depth inference (@1036, CUDA)
  2. InkPrior v2 + VoidPrior + Guided Fusion + OpenGL Normal map
  3. SLIC Ink Regions + Contact-Point Depth Ordering
  4. Optional SlimSAM-uniform-77 object-whole mask constraints (`object_masks.py`)
  5. 3-Layer RGBA Cutouts + Telea narrow-ring fill (`build_three_layers.py`)
  6. Exhibition Stage Poster (`render_stage.py`) + Die-Cut White-Edge Standee Sideview (`render_sideview.py`)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline.config import ASSETS_DIR, MODELS_DIR, PROJECT_ROOT

TEAMMATE_DIR = ASSETS_DIR / "teammate"
DAV2_MODEL_DIR = MODELS_DIR / "depth-anything-v2-large"
SLIMSAM_MODEL_DIR = MODELS_DIR / "SlimSAM-uniform-77"


def _offline_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def _run_module(module: str, args: List[str]) -> str:
    cmd = [sys.executable, "-m", module, *args]
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=_offline_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Teammate module {module} failed (code={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def _auto_group_layers(scene_json_path: Path) -> Tuple[List[int], List[int], List[int]]:
    """
    Partition contact-ordered SLIC layers into (far, mid, near) IDs automatically
    using each layer's monotonic `level` (higher level = closer to viewer).
    Ensures every group has at least 1 non-empty layer.
    """
    scene = json.loads(scene_json_path.read_text(encoding="utf-8"))
    layers = sorted(scene.get("layers", []), key=lambda x: float(x["level"]))
    ids = [int(x["id"]) for x in layers]
    if len(ids) < 3:
        return ids[:1], ids[1:2] or ids[:1], ids[2:] or ids[-1:]

    # Split by cumulative level quantiles (robust to varying region counts 6..14)
    levels = np.array([float(x["level"]) for x in layers], dtype=np.float32)
    q_far, q_near = float(np.quantile(levels, 0.36)), float(np.quantile(levels, 0.68))

    far = [int(x["id"]) for x in layers if float(x["level"]) <= q_far]
    mid = [int(x["id"]) for x in layers if q_far < float(x["level"]) <= q_near]
    near = [int(x["id"]) for x in layers if float(x["level"]) > q_near]

    # Guarantee non-empty groups
    if not far:
        far = [ids[0]]
    if not near:
        near = [ids[-1]]
    if not mid:
        rem = [i for i in ids if i not in far and i not in near]
        if rem:
            mid = rem
        else:
            mid = [ids[len(ids) // 2]]
            far = [i for i in far if i not in mid] or [ids[0]]
            near = [i for i in near if i not in mid] or [ids[-1]]
    return sorted(far), sorted(mid), sorted(near)


def _export_web_previews(scene_out: Path) -> None:
    """Convert 16-bit PNG depth maps to crisp 8-bit grayscale & Inferno JPGs for browser display."""
    for src_name, dst_gray, dst_color in [
        ("depth16.png", "depth_vis.jpg", "depth_inferno.jpg"),
        ("depth_model16.png", "depth_model_vis.jpg", None),
    ]:
        p = scene_out / src_name
        if not p.exists():
            continue
        raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.dtype == np.uint16:
            d8 = np.clip(np.round(raw.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
        else:
            d8 = raw if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(str(scene_out / dst_gray), d8, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if dst_color:
            cm = cv2.applyColorMap(d8, cv2.COLORMAP_INFERNO)
            cv2.imwrite(str(scene_out / dst_color), cm, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Also build a compact web-scaled copy of layers3/*.png if original is huge (> 1600px)
    layers_dir = scene_out / "layers3"
    if layers_dir.exists():
        for name in ("far", "mid", "near"):
            p = layers_dir / f"{name}.png"
            if not p.exists():
                continue
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            h, w = im.shape[:2]
            max_side = max(h, w)
            if max_side > 1400:
                s = 1400.0 / max_side
                im_web = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            else:
                im_web = im
            cv2.imwrite(str(layers_dir / f"{name}_web.png"), im_web)


def run_teammate_pipeline(
    scene_id: str,
    image_path: Path,
    title: str,
    subtitle: str,
    captions: str = "远山 · 留白,中景 · 坡崖,近景 · 树石",
    linked_scene_id: Optional[str] = None,
    use_slimsam: bool = False,
    framing: str = "gaoyuan",
    shift: str = "24,10,3",
    device: str = "cuda",
) -> Dict:
    """Run the teammate's complete guhua-stereo-viewer pipeline and emit web-ready manifest."""
    t0 = time.perf_counter()
    out_dir = TEAMMATE_DIR / scene_id
    layers_dir = out_dir / "layers3"
    out_dir.mkdir(parents=True, exist_ok=True)
    layers_dir.mkdir(parents=True, exist_ok=True)

    # 1. Core pipeline: DAV2-Large -> InkPrior v2 + VoidPrior -> SLIC -> Contact Ordering
    log_core = _run_module(
        "third_party.guhua_stereo.run_pipeline",
        [
            str(image_path),
            "--model",
            str(DAV2_MODEL_DIR),
            "--size",
            "1036",
            "--framing",
            framing,
            "--device",
            device,
            "--out",
            str(out_dir),
        ],
    )

    # 2. Optional SlimSAM object-whole masks (commit 0dfdd0e)
    objects_png: Optional[Path] = None
    objects_meta = None
    if use_slimsam and SLIMSAM_MODEL_DIR.exists():
        obj_dir = out_dir / "objects"
        _run_module(
            "third_party.guhua_stereo.object_masks",
            [
                str(out_dir / "original.jpg"),
                "--model",
                str(SLIMSAM_MODEL_DIR),
                "--points-per-crop",
                "24",
                "--device",
                device,
                "--out",
                str(obj_dir),
            ],
        )
        objects_png = obj_dir / "objects.png"
        obj_json = obj_dir / "objects.json"
        if obj_json.exists():
            objects_meta = json.loads(obj_json.read_text(encoding="utf-8"))

    # 3. Auto-group contact-ordered regions into far/mid/near + build 3 RGBA cutouts
    far_ids, mid_ids, near_ids = _auto_group_layers(out_dir / "scene.json")
    build_args = [
        "--image",
        str(out_dir / "original.jpg"),
        "--labels",
        str(out_dir / "labels.png"),
        "--near",
        ",".join(map(str, near_ids)),
        "--mid",
        ",".join(map(str, mid_ids)),
        "--far",
        ",".join(map(str, far_ids)),
        "--shift",
        shift,
        "--out",
        str(layers_dir),
    ]
    if objects_png and objects_png.exists():
        build_args += ["--objects", str(objects_png)]
    log_layers = _run_module("third_party.guhua_stereo.build_three_layers", build_args)

    # 4. Stage Poster (`render_stage.py`) & Die-Cut White-Edge Standee Sideview (`render_sideview.py`)
    _run_module(
        "third_party.guhua_stereo.render_stage",
        [
            "--src",
            str(layers_dir),
            "--labels",
            str(out_dir / "labels.png"),
            "--out",
            str(layers_dir / "render.jpg"),
            "--shift",
            shift,
            "--title",
            f"{title} · 三层剪纸",
            "--captions",
            captions,
        ],
    )
    _run_module(
        "third_party.guhua_stereo.render_sideview",
        [
            "--src",
            str(layers_dir),
            "--labels",
            str(out_dir / "labels.png"),
            "--out",
            str(layers_dir / "sideview.jpg"),
        ],
    )

    # 5. Export browser-friendly previews
    _export_web_previews(out_dir)

    scene_meta = json.loads((out_dir / "scene.json").read_text(encoding="utf-8"))
    layers3_meta = json.loads((layers_dir / "layers3.json").read_text(encoding="utf-8"))
    elapsed_s = round(time.perf_counter() - t0, 2)

    manifest = {
        "id": scene_id,
        "title": title,
        "subtitle": subtitle,
        "linkedSceneId": linked_scene_id,
        "repo": "tpuyoung123/guhua-stereo-viewer",
        "commit": "0dfdd0e",
        "elapsedSec": elapsed_s,
        "width": scene_meta["image"]["width"],
        "height": scene_meta["image"]["height"],
        "useSlimSAM": bool(use_slimsam and objects_png and objects_png.exists()),
        "regionsCount": len(scene_meta.get("layers", [])),
        "groups": layers3_meta.get("groups", {}),
        "shiftPx": layers3_meta.get("shift_px", {}),
        "inpaintedFraction": round(float(layers3_meta.get("inpainted_fraction", 0.0)), 4),
        "objectMoves": layers3_meta.get("objects", {}).get("moves", []),
        "objectNotes": layers3_meta.get("objects", {}).get("notes", []),
        "objectsCount": len(objects_meta.get("objects", [])) if objects_meta else 0,
        "files": {
            "original": "original.jpg",
            "depthVis": "depth_vis.jpg",
            "depthInferno": "depth_inferno.jpg",
            "depthModelVis": "depth_model_vis.jpg",
            "normal": "normal.png",
            "contacts": "contacts.jpg",
            "sideview": "layers3/sideview.jpg",
            "stage": "layers3/render.jpg",
            "preview": "layers3/preview.jpg",
            "lookLeft": "layers3/look_left.jpg",
            "lookRight": "layers3/look_right.jpg",
            "aligned": "layers3/aligned.jpg",
            "layerFar": "layers3/far_web.png",
            "layerMid": "layers3/mid_web.png",
            "layerNear": "layers3/near_web.png",
            "objectsOverlay": "objects/objects_overlay.jpg" if (out_dir / "objects" / "objects_overlay.jpg").exists() else None,
            "objectsVis": "objects/objects_vis.jpg" if (out_dir / "objects" / "objects_vis.jpg").exists() else None,
        },
        "logs": {
            "core": log_core,
            "layers": log_layers,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
