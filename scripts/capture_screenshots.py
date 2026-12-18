"""Launch local FastAPI server & capture real Chromium WebGL screenshots for visual inspection."""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(r"C:\Users\14386\.gemini\antigravity-cli\brain\bc475ac1-499f-4707-97c7-34f880a77970\scratch\screenshots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_server(url: str, timeout: float = 20.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError("Server did not start in time")


def main() -> None:
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--host", "127.0.0.1", "--port", "8765", "--log-level", "warning"],
        cwd=str(ROOT),
    )
    try:
        wait_for_server("http://127.0.0.1:8765/api/health")
        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="msedge",
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=d3d11",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            page = browser.new_page(viewport={"width": 1440, "height": 840})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

            page.goto("http://127.0.0.1:8765/", wait_until="networkidle")
            # Wait for scroll curtain to finish and zones to stream
            page.wait_for_timeout(2800)

            # 1. 千里江山图 Default View (Center + Minimap + Zone Streaming HUD)
            page.screenshot(path=str(OUT_DIR / "01_qianli_default.png"))
            print("Saved 01_qianli_default.png")

            # 2. 千里江山图 Pan right to iconic Pavilion Bridge + Oblique +18 deg + Zoom 1.9x (UHD Streaming!)
            page.evaluate("""() => {
                const eng = window.__guofengEngine;
                eng.panToNormalized(0.84, 0.56);
                eng.setCameraTarget({ yaw: 0.30, pitch: 0.05, zoom: 1.95 });
            }""")
            page.wait_for_timeout(2200)
            page.screenshot(path=str(OUT_DIR / "02_qianli_bridge_pan_zoom_uhd.png"))
            print("Saved 02_qianli_bridge_pan_zoom_uhd.png")

            # 3. 千里江山图 Exploded 3D Layers + Oblique View
            page.evaluate("""() => {
                const eng = window.__guofengEngine;
                eng.panToNormalized(0.54, 0.50);
                eng.setCameraTarget({ yaw: 0.36, pitch: 0.10, zoom: 1.10 });
                eng.setExplode(0.36);
                eng.setInpaintReveal(1.0);
            }""")
            page.wait_for_timeout(1600)
            page.screenshot(path=str(OUT_DIR / "03_qianli_exploded_3d.png"))
            print("Saved 03_qianli_exploded_3d.png")

            # 4. Split-Screen: Single-Pass Global DAV2 (Left) vs v5 Per-Layer Stitched Depth (Right)!
            page.evaluate("""() => {
                const eng = window.__guofengEngine;
                eng.setExplode(0.0);
                eng.panToNormalized(0.56, 0.50);
                eng.setCameraTarget({ yaw: 0.0, pitch: 0.0, zoom: 1.50 });
                eng.setLeftConfig({ group: 'ours', viewMode: 2, depthSource: 1, renderStyle: 2 });
                eng.setRightConfig({ group: 'ours', viewMode: 2, depthSource: 0, renderStyle: 2 });
                eng.setSplitX(0.5);
                eng.setSplitEnabled(true);
            }""")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT_DIR / "04_v5_global_vs_perlayer_depth.png"))
            print("Saved 04_v5_global_vs_perlayer_depth.png")

            # 4b. Split-Screen 3D: Apple Spatial Cutout (Left) vs Hybrid 2.5D Sharp Layers (Right) at oblique angle!
            page.evaluate("""() => {
                const eng = window.__guofengEngine;
                eng.setCameraTarget({ yaw: 0.30, pitch: 0.06, zoom: 1.35 });
                eng.setLeftConfig({ group: 'ours', viewMode: 0, depthSource: 0, renderStyle: 1 });
                eng.setRightConfig({ group: 'ours', viewMode: 0, depthSource: 0, renderStyle: 2 });
                eng.setSplitX(0.5);
                eng.setSplitEnabled(true);
            }""")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT_DIR / "04b_apple_vs_hybrid25d.png"))
            print("Saved 04b_apple_vs_hybrid25d.png")

            # 4c. Switch to Teammate's benchmark painting: 沈周《亭柳图》 (Adaptive K-Layer 2.5D + Apple Exploded!)
            page.evaluate("() => window.__guofengEngine.setSplitEnabled(false)")
            if page.locator("#scene-select option[value='shenzhou_pavilion']").count() > 0:
                page.select_option("#scene-select", "shenzhou_pavilion")
                page.wait_for_timeout(3200)
                page.evaluate("""() => {
                    const eng = window.__guofengEngine;
                    eng.setRenderStyle(2);
                    eng.setCameraTarget({ yaw: 0.28, pitch: 0.06, zoom: 1.15 });
                }""")
                page.wait_for_timeout(1600)
                page.screenshot(path=str(OUT_DIR / "04c_shenzhou_pavilion_v5_25d.png"))
                print("Saved 04c_shenzhou_pavilion_v5_25d.png")

                # Exploded Adaptive Layers on 亭柳图!
                page.evaluate("""() => {
                    const eng = window.__guofengEngine;
                    eng.setRenderStyle(1);
                    eng.setExplode(0.32);
                    eng.setCameraTarget({ yaw: 0.36, pitch: 0.08, zoom: 1.02 });
                }""")
                page.wait_for_timeout(1400)
                page.screenshot(path=str(OUT_DIR / "04d_shenzhou_apple_exploded.png"))
                print("Saved 04d_shenzhou_apple_exploded.png")
                page.evaluate("() => { window.__guofengEngine.setExplode(0.0); window.__guofengEngine.setRenderStyle(2); }")

            # 5. Switch to 溪山行旅图 (Tall monumental scroll) + angled parallax view
            page.evaluate("() => window.__guofengEngine.setSplitEnabled(false)")
            page.select_option("#scene-select", "xishan_xinglv")
            page.wait_for_timeout(3200)
            page.evaluate("""() => {
                const eng = window.__guofengEngine;
                eng.panToNormalized(0.5, 0.65);
                eng.setCameraTarget({ yaw: 0.26, pitch: 0.05, zoom: 1.25 });
            }""")
            page.wait_for_timeout(1800)
            page.screenshot(path=str(OUT_DIR / "05_xishan_xinglv_3d.png"))
            print("Saved 05_xishan_xinglv_3d.png")

            # 6. Switch to 早春图 (Three-Distances ink masterpiece) + angled view
            page.select_option("#scene-select", "zaochun_tu")
            page.wait_for_timeout(3200)
            page.evaluate("""() => {
                const eng = window.__guofengEngine;
                eng.setCameraTarget({ yaw: -0.25, pitch: 0.06, zoom: 1.32 });
            }""")
            page.wait_for_timeout(1800)
            page.screenshot(path=str(OUT_DIR / "06_zaochun_tu_3d.png"))
            print("Saved 06_zaochun_tu_3d.png")

            browser.close()
            if errors:
                print("BROWSER CONSOLE ERRORS:", errors)
            else:
                print("ZERO BROWSER CONSOLE ERRORS!")
    finally:
        srv.terminate()
        srv.wait(timeout=10)


if __name__ == "__main__":
    main()
