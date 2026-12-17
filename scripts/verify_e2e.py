"""End-to-end verification for Guofeng Scroll 3D v2 (Partitioned Ultra-HD Streaming)."""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
from fastapi.testclient import TestClient

from server.app import app


def main() -> None:
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200, r_health.text
    print("HEALTH:", r_health.json())

    r_scenes = client.get("/api/scenes")
    assert r_scenes.status_code == 200
    scenes = r_scenes.json()["scenes"]
    print(
        "SCENES:",
        [(s["id"], s["layout"], f"{s['width']}x{s['height']}", len(s["zones"]), s["models"]["depth"]) for s in scenes],
    )
    assert len(scenes) >= 3, "Expected all 3 authentic ultra-HD masterpieces"

    # Verify zone streaming textures on 千里江山图
    s0 = next(s for s in scenes if "qianli" in s["id"])
    z0 = s0["zones"][0]
    for url in [
        f"{s0['baseUrl']}/{s0['overview']['image']}",
        f"{s0['baseUrl']}/zones/{z0['id']}/{z0['assets']['original']}",
        f"{s0['baseUrl']}/zones/{z0['id']}/{z0['assets']['originalSr']}",
        f"{s0['baseUrl']}/zones/{z0['id']}/{z0['layers'][0]['oursTexture']}",
        f"{s0['baseUrl']}/zones/{z0['id']}/{z0['layers'][0]['tradTexture']}",
    ]:
        r = client.get(url)
        assert r.status_code == 200 and len(r.content) > 1000, f"Failed: {url}"
    print("PARTITIONED ZONE ASSETS: OK")

    r_web = client.get("/")
    assert r_web.status_code == 200 and "Guofeng Scroll 3D" in r_web.text
    print("WEB FRONTEND INDEX: OK")

    r_schema = client.get("/api/composable-schema")
    assert r_schema.status_code == 200, r_schema.text
    schema = r_schema.json()
    print("COMPOSABLE SCHEMA:", len(schema["estimators"]), "estimators,", len(schema["modifiers"]), "modifiers,", len(schema["presets"]), "presets")
    assert len(schema["estimators"]) == 4 and len(schema["modifiers"]) >= 7

    # Live compose-depth test (stacking teammate + CLPD + ours dynamically!)
    r_comp = client.post(
        f"/api/scenes/{s0['id']}/compose-depth",
        json={
            "preset": "optimal_fusion",
            "weights": {"m1_vit": 0.35, "m2_depthpro": 0.10, "m3_semantic": 0.35, "m4_domain_bridge": 0.20},
            "modifiers": ["clpd_sky_water", "clpd_tree_anchor", "clpd_arch_boost", "tm_void_prior", "tm_contact_order", "sanyuan_guided"],
            "rebuildLayers": False,
        },
    )
    assert r_comp.status_code == 200, r_comp.text
    comp = r_comp.json()
    print("LIVE COMPOSE DEPTH:", comp["elapsedMs"], "ms, modifiers:", comp["activeComposition"]["modifiers"])

    img = Image.open(ROOT / "assets" / "scenes" / s0["id"] / "overview.jpg").crop((200, 100, 520, 420))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    r_roi = client.post("/api/enhance-roi", json={"imageBase64": b64, "scale": 2})
    assert r_roi.status_code == 200, r_roi.text
    roi = r_roi.json()
    print("ROI 4060 BOOST:", {k: v for k, v in roi.items() if k != "imageBase64"})
    assert roi["width"] == 640 and roi["height"] == 640
    print("ALL V4 COMPOSABLE END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
