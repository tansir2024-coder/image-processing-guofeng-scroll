from __future__ import annotations

import base64
import io
import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
import torch

from pipeline.config import ASSETS_DIR, PROJECT_ROOT, SCENES_DIR, PipelineConfig
from pipeline.depth_methods import get_composable_schema
from pipeline.runner import apply_scribbles_to_scene, compose_scene_depth, run_pipeline
from pipeline.v8.runner_v8 import run_v8_pipeline
from pipeline.superres import DetailEnhancer
from pipeline.teammate_runner import TEAMMATE_DIR, run_teammate_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

UPLOADS_DIR = ASSETS_DIR / "uploads"
VERSIONS_DIR = ASSETS_DIR / "versions"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
SCENES_DIR.mkdir(parents=True, exist_ok=True)
VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
TEAMMATE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Guofeng Scroll 3D API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount generated scenes, preserved historical versions & teammate showcase directories
app.mount("/assets/scenes", StaticFiles(directory=str(SCENES_DIR)), name="scenes")
app.mount("/assets/versions", StaticFiles(directory=str(VERSIONS_DIR)), name="versions")
app.mount("/assets/teammate", StaticFiles(directory=str(TEAMMATE_DIR)), name="teammate")

# In-memory job tracker & GPU lock (serializes heavy CUDA operations on 8GB VRAM)
_gpu_lock = threading.Lock()
_jobs: Dict[str, Dict] = {}
_roi_enhancer: Optional[DetailEnhancer] = None


class RoiRequest(BaseModel):
    imageBase64: str
    scale: int = 2


class ScribbleItem(BaseModel):
    x: float
    y: float
    radius: float = 0.03
    targetDepth: float = 0.5


class ScribbleRefineRequest(BaseModel):
    scribbles: list[ScribbleItem] = []
    w1: float = 0.30
    w2: float = 0.40
    w3: float = 0.30


class ComposeDepthRequest(BaseModel):
    preset: str = "custom"
    weights: Dict[str, float] = {"m1_vit": 1.0}
    modifiers: list[str] = [
        "clpd_sky_water",
        "clpd_tree_anchor",
        "clpd_arch_boost",
        "tm_void_prior",
        "tm_contact_order",
    ]
    scribbles: list[ScribbleItem] = []
    params: Dict[str, float | int | str] = {}
    rebuildLayers: bool = False


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()
    if not base:
        base = "scroll"
    return f"{base}_{uuid.uuid4().hex[:6]}"


def _get_roi_enhancer() -> DetailEnhancer:
    global _roi_enhancer
    if _roi_enhancer is None:
        _roi_enhancer = DetailEnhancer(PipelineConfig())
    return _roi_enhancer


def _release_roi_enhancer() -> None:
    global _roi_enhancer
    if _roi_enhancer is not None:
        _roi_enhancer.release()
        _roi_enhancer = None


@app.get("/api/health")
def health() -> Dict:
    cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda else "CPU"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda
        else 0.0
    )
    return {
        "status": "ok",
        "cuda": cuda,
        "device": gpu_name,
        "vramGB": vram_gb,
        "scenesCount": len(list_scenes()["scenes"]),
    }


def _collect_scenes_in_dir(root_dir: Path, url_prefix: str) -> list[Dict]:
    scenes = []
    if root_dir.exists():
        for folder in sorted(root_dir.iterdir()):
            manifest_path = folder / "manifest.json"
            if folder.is_dir() and manifest_path.exists():
                try:
                    data = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if data.get("version", 1) < 2 or "zones" not in data:
                        continue
                    data["baseUrl"] = f"{url_prefix}/{folder.name}"
                    scenes.append(data)
                except Exception as exc:
                    logger.warning("Skipping corrupt manifest %s: %s", manifest_path, exc)
    return scenes


@app.get("/api/scenes")
def list_scenes(version: Optional[str] = None) -> Dict:
    if version and version != "latest":
        safe_v = re.sub(r"[^a-zA-Z0-9_.-]+", "", version)
        v_dir = VERSIONS_DIR / safe_v
        if not v_dir.exists():
            raise HTTPException(status_code=404, detail=f"Version {safe_v} not found")
        return {"version": safe_v, "scenes": _collect_scenes_in_dir(v_dir, f"/assets/versions/{safe_v}")}
    return {"version": "latest", "scenes": _collect_scenes_in_dir(SCENES_DIR, "/assets/scenes")}


@app.get("/api/versions")
def list_versions() -> Dict:
    """List latest + all preserved playable historical versions for 1-click in-browser comparison."""
    versions = [
        {
            "id": "latest",
            "label": "✨ v8 最新版 (真深度 LDI + 真色域)",
            "notes": "v8 真深度遮挡感知 LDI：连续面无缝衔接 + 真实遮挡 1px 撕裂 + 分块 SDXL 补全 + sRGB 真色彩",
            "scenesCount": len(_collect_scenes_in_dir(SCENES_DIR, "/assets/scenes")),
        }
    ]
    if VERSIONS_DIR.exists():
        hist_items = []
        for vdir in sorted([p for p in VERSIONS_DIR.iterdir() if p.is_dir()], reverse=True):
            meta_file = vdir / "version_meta.json"
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
                except Exception:
                    meta = {}
            sc_list = _collect_scenes_in_dir(vdir, f"/assets/versions/{vdir.name}")
            if not sc_list:
                continue
            hist_items.append(
                (
                    int(meta.get("order", 0)),
                    vdir.name,
                    {
                        "id": vdir.name,
                        "label": meta.get("label", f"📜 历史 · {vdir.name}"),
                        "notes": meta.get("notes", ""),
                        "scenesCount": len(sc_list),
                    },
                )
            )
        hist_items.sort(key=lambda x: (x[0], x[1]), reverse=True)
        versions.extend(item[2] for item in hist_items)
    return {"versions": versions}


@app.get("/api/scenes/{scene_id}")
def get_scene(scene_id: str) -> Dict:
    manifest_path = SCENES_DIR / scene_id / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Scene not found")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["baseUrl"] = f"/assets/scenes/{scene_id}"
    return data


def _run_upload_job(
    job_id: str,
    upload_path: Path,
    scene_id: str,
    title: str,
    subtitle: str,
    style: str,
    num_layers: int,
    dilation_px: int,
) -> None:
    def progress_cb(stage: str, pct: float, msg: str) -> None:
        _jobs[job_id].update(
            {
                "stage": stage,
                "progress": round(pct, 3),
                "message": msg,
            }
        )

    try:
        with _gpu_lock:
            _release_roi_enhancer()
            cfg = PipelineConfig(num_layers=num_layers if num_layers > 0 else 6, dilation_px=dilation_px)
            manifest = run_v8_pipeline(
                image_path=upload_path,
                scene_id=scene_id,
                title=title,
                subtitle=subtitle,
                style=style,
                output_root=SCENES_DIR,
                config=cfg,
                num_layers=num_layers if num_layers > 0 else None,
                reuse_cached_models=False,
                progress_cb=progress_cb,
            )
            manifest["baseUrl"] = f"/assets/scenes/{scene_id}"
            _jobs[job_id].update(
                {
                    "status": "done",
                    "progress": 1.0,
                    "stage": "done",
                    "message": "预处理完成",
                    "manifest": manifest,
                }
            )
    except Exception as exc:
        logger.exception("Upload preprocessing failed for job %s", job_id)
        _jobs[job_id].update(
            {
                "status": "error",
                "message": str(exc),
            }
        )


@app.post("/api/upload")
async def upload_painting(
    file: UploadFile = File(...),
    title: str = Form("自定义山水局部"),
    subtitle: str = Form("实时上传 · 自适应立体场景"),
    style: str = Form("blue-green"),
    num_layers: int = Form(0),
    dilation_px: int = Form(48),
) -> JSONResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

    stem = Path(file.filename or "scroll").stem
    scene_id = _slugify(stem)
    upload_path = UPLOADS_DIR / f"{scene_id}.jpg"
    img.save(upload_path, quality=95, subsampling=0)

    job_id = uuid.uuid4().hex[:10]
    _jobs[job_id] = {
        "jobId": job_id,
        "sceneId": scene_id,
        "status": "running",
        "stage": "queued",
        "progress": 0.02,
        "message": "已加入处理队列，等待 GPU 资源...",
        "manifest": None,
    }

    worker = threading.Thread(
        target=_run_upload_job,
        args=(
            job_id,
            upload_path,
            scene_id,
            title,
            subtitle,
            style,
            0 if num_layers <= 0 else max(3, min(8, num_layers)),
            max(24, min(128, dilation_px)),
        ),
        daemon=True,
    )
    worker.start()

    return JSONResponse({"jobId": job_id, "sceneId": scene_id})


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict:
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/enhance-roi")
def enhance_roi(req: RoiRequest) -> Dict:
    """
    On-demand local 4060 GPU ROI detail boost when zoomed deeply into a painting detail.
    Accepts data URL or raw base64 PNG/JPEG and returns enhanced base64 JPEG.
    """
    t0 = time.perf_counter()
    b64_data = req.imageBase64
    if "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]

    try:
        raw = base64.b64decode(b64_data)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")

    # Cap input ROI so latency stays sub-second on RTX 4060
    max_roi = 512
    if max(pil_img.size) > max_roi:
        pil_img.thumbnail((max_roi, max_roi), Image.Resampling.LANCZOS)

    scale = 2 if req.scale <= 2 else 4
    with _gpu_lock:
        enhancer = _get_roi_enhancer()
        sr_img, backend = enhancer.enhance_roi_pil(pil_img, scale=scale)

    buf = io.BytesIO()
    sr_img.save(buf, format="JPEG", quality=93, subsampling=0)
    out_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "imageBase64": out_b64,
        "width": sr_img.width,
        "height": sr_img.height,
        "scale": scale,
        "backend": backend,
        "elapsedMs": elapsed_ms,
    }


@app.get("/api/composable-schema")
def composable_schema() -> Dict:
    """Return all decoupled base estimators, stackable modifier functions, and preset recipes."""
    return get_composable_schema()


@app.post("/api/scenes/{scene_id}/compose-depth")
def compose_depth(scene_id: str, req: ComposeDepthRequest) -> Dict:
    """
    Stackable / Toggleable Function Composition API:
    Dynamically runs any checked subset of our methods + CLPD SegFormer-B5 geometric priors
    + Teammate `guhua-stereo-viewer` priors + Domain Bridge + Scribbles across all zones!
    """
    scene_dir = SCENES_DIR / scene_id
    if not (scene_dir / "manifest.json").exists():
        raise HTTPException(status_code=404, detail="Scene not found")
    scribbles = [s.model_dump() for s in req.scribbles]
    if req.rebuildLayers:
        with _gpu_lock:
            _release_roi_enhancer()
            return compose_scene_depth(
                scene_dir=scene_dir,
                weights=req.weights,
                enabled_modifiers=req.modifiers,
                scribbles=scribbles,
                params=req.params,
                rebuild_layers=True,
                preset=req.preset,
            )
    return compose_scene_depth(
        scene_dir=scene_dir,
        weights=req.weights,
        enabled_modifiers=req.modifiers,
        scribbles=scribbles,
        params=req.params,
        rebuild_layers=False,
        preset=req.preset,
    )


@app.post("/api/scenes/{scene_id}/scribble-refine")
def scribble_refine(scene_id: str, req: ScribbleRefineRequest) -> Dict:
    """
    Route 3b: Fast (< 1s) sparse brush edge-aware depth refinement & fusion baking.
    """
    scene_dir = SCENES_DIR / scene_id
    if not (scene_dir / "manifest.json").exists():
        raise HTTPException(status_code=404, detail="Scene not found")
    scribbles = [s.model_dump() for s in req.scribbles]
    return apply_scribbles_to_scene(scene_dir, scribbles, weights=(req.w1, req.w2, req.w3))


@app.get("/api/teammate/scenes")
def list_teammate_scenes() -> Dict:
    """List all deployed teammate (`guhua-stereo-viewer`) showcase scenes & artifacts."""
    items = []
    if TEAMMATE_DIR.exists():
        order = {"xishan_crop": 0, "shenzhou_pavilion": 1, "zhashibiao_album": 2}
        folders = sorted(
            [p for p in TEAMMATE_DIR.iterdir() if p.is_dir()],
            key=lambda p: (order.get(p.name, 99), p.name),
        )
        for folder in folders:
            mp = folder / "manifest.json"
            if not mp.exists():
                continue
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                data["baseUrl"] = f"/assets/teammate/{folder.name}"
                items.append(data)
            except Exception as exc:
                logger.warning("Skipping corrupt teammate manifest %s: %s", mp, exc)
    return {"scenes": items, "repo": "tpuyoung123/guhua-stereo-viewer", "commit": "0dfdd0e"}


@app.post("/api/teammate/run-current/{scene_id}")
def run_teammate_on_scene(scene_id: str, use_slimsam: bool = False) -> Dict:
    """Run teammate's full pipeline on an existing gallery painting (e.g., uploaded painting)."""
    src_scene = SCENES_DIR / scene_id
    src_manifest_path = src_scene / "manifest.json"
    if not src_manifest_path.exists():
        raise HTTPException(status_code=404, detail="Source scene not found")
    src_meta = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    # Pick overview or first zone base texture as input
    candidate = src_scene / "overview.jpg"
    if not candidate.exists():
        candidate = src_scene / "zone_0" / "base.jpg"
    if not candidate.exists():
        raise HTTPException(status_code=404, detail="Source image not found")

    tm_id = f"custom_{scene_id}"
    with _gpu_lock:
        _release_roi_enhancer()
        manifest = run_teammate_pipeline(
            scene_id=tm_id,
            image_path=candidate,
            title=src_meta.get("title", scene_id),
            subtitle="由当前画作实时运行队友管线生成",
            linked_scene_id=scene_id,
            use_slimsam=use_slimsam,
        )
    manifest["baseUrl"] = f"/assets/teammate/{tm_id}"
    return manifest


# Optional static mount for built frontend (single-command production serving)
_WEB_DIST = PROJECT_ROOT / "web" / "dist"
if _WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_WEB_DIST), html=True), name="web")
