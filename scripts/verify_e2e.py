"""End-to-end verification of FastAPI backend, generated scene packs, built frontend, and 4060 ROI SR."""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
from fastapi.testclient import TestClient

from server.app import app


def main() -> None:
    # Normalize any absolute local path in manifest depth model name for clean portable display
    for mpath in (ROOT / "assets" / "scenes").glob("*/manifest.json"):
        data = json.loads(mpath.read_text(encoding="utf-8"))
        if "depth-anything-v2-base" in str(data.get("models", {}).get("depth", "")).lower():
            data["models"]["depth"] = "Depth-Anything-V2-Base"
            mpath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200, r_health.text
    print("HEALTH:", r_health.json())

    r_scenes = client.get("/api/scenes")
    assert r_scenes.status_code == 200
    scenes = r_scenes.json()["scenes"]
    print("SCENES:", [(s["id"], s["width"], s["height"], len(s["layers"]), s["models"]) for s in scenes])
    assert len(scenes) >= 2, "Expected at least 2 preprocessed scenes"

    s0 = scenes[0]
    for fname in [
        s0["assets"]["original"],
        s0["assets"]["originalSr"],
        s0["assets"]["detailHf"],
        s0["assets"]["depthInk"],
        s0["assets"]["depthColor"],
        s0["assets"]["normal"],
        s0["assets"]["waterMask"],
        s0["layers"][0]["oursTexture"],
        s0["layers"][0]["tradTexture"],
        s0["layers"][0]["depthTexture"],
    ]:
        r_tex = client.get(f"{s0['baseUrl']}/{fname}")
        assert r_tex.status_code == 200 and len(r_tex.content) > 500, f"Failed asset: {fname}"
    print("STATIC TEXTURES: OK")

    r_web = client.get("/")
    assert r_web.status_code == 200 and "Guofeng Scroll 3D" in r_web.text
    print("WEB FRONTEND INDEX: OK")

    img = Image.open(ROOT / "assets" / "scenes" / "qianli_jiangshan" / "original.jpg").crop((200, 200, 520, 520))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    r_roi = client.post("/api/enhance-roi", json={"imageBase64": b64, "scale": 2})
    assert r_roi.status_code == 200, r_roi.text
    roi = r_roi.json()
    print("ROI 4060 BOOST:", {k: v for k, v in roi.items() if k != "imageBase64"})
    assert roi["width"] == 640 and roi["height"] == 640
    print("ALL END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
