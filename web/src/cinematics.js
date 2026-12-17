/**
 * Layout-aware cinematic camera choreography presets supporting ultra-wide horizontal scrolls
 * (千里江山图), tall monumental vertical scrolls (溪山行旅图 / 早春图), and standard crops.
 */

function smoothstep(t) {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export const CINEMATIC_PRESETS = {
  scroll_intro: {
    name: "长卷漫游入画",
    duration: 15.0,
    update(t, engine) {
      const layout = engine.manifest?.layout || "standard";
      const bounds = engine.getPanBounds(1.15);
      engine.setExplode(0);
      engine.setSplitEnabled(false);
      engine.setViewMode(0);

      if (t < 2.4) {
        const p = smoothstep(t / 2.4);
        engine.setReliefProgress(p);
        const startPanX = layout === "wide-scroll" ? -bounds.maxX * 0.78 : 0;
        const startPanY = layout === "tall-scroll" ? -bounds.maxY * 0.75 : 0;
        engine.setCameraTarget({ yaw: lerp(-0.08, 0.04, p), pitch: 0.02, zoom: lerp(0.95, 1.18, p), panX: startPanX, panY: startPanY });
      } else {
        // Smooth museum scroll glide across the entire ultra-HD painting!
        const p = smoothstep((t - 2.4) / 12.6);
        engine.setReliefProgress(1.0);
        if (layout === "wide-scroll") {
          const panX = lerp(-bounds.maxX * 0.78, bounds.maxX * 0.82, p);
          const yaw = Math.sin(p * Math.PI * 2.0) * 0.16;
          const zoom = 1.18 + 0.18 * Math.sin(p * Math.PI);
          engine.setCameraTarget({ yaw, pitch: 0.02 * Math.sin(p * Math.PI * 2.0), zoom, panX, panY: 0 });
        } else if (layout === "tall-scroll") {
          const panY = lerp(-bounds.maxY * 0.78, bounds.maxY * 0.76, p);
          const yaw = Math.sin(p * Math.PI * 2.0) * 0.18;
          engine.setCameraTarget({ yaw, pitch: lerp(-0.05, 0.06, p), zoom: 1.18, panX: 0, panY });
        } else {
          engine.setCameraTarget({
            yaw: Math.sin(p * Math.PI * 2.0) * 0.24,
            pitch: Math.sin(p * Math.PI) * 0.08,
            zoom: 1.15 + 0.22 * Math.sin(p * Math.PI),
            panX: Math.sin(p * Math.PI) * 0.12,
            panY: 0,
          });
        }
        if (p > 0.35 && p < 0.65) {
          engine.setContourPulse(((p - 0.35) / 0.3) * 1.25 - 0.1);
        } else {
          engine.setContourPulse(-0.3);
        }
      }
    },
  },

  wide_parallax: {
    name: "大角度视差漫游",
    duration: 11.0,
    update(t, engine) {
      const p = t / 11.0;
      engine.setReliefProgress(1.0);
      engine.setExplode(0);
      engine.setSplitEnabled(false);
      engine.setViewMode(0);
      engine.setControlGroup("ours");
      const yaw = Math.sin(p * Math.PI * 2.0) * 0.36; // +/- 21 deg
      const pitch = Math.sin(p * Math.PI * 4.0) * 0.07;
      const zoom = 1.28 + 0.22 * Math.sin(p * Math.PI);
      const basePanX = engine.camHome.panX;
      const basePanY = engine.camHome.panY;
      engine.setCameraTarget({
        yaw,
        pitch,
        zoom,
        panX: basePanX - Math.sin(p * Math.PI * 2.0) * 0.18,
        panY: basePanY,
      });
    },
  },

  explode_growth: {
    name: "爆炸分层与补全生长",
    duration: 13.0,
    update(t, engine) {
      engine.setReliefProgress(1.0);
      engine.setSplitEnabled(false);
      engine.setViewMode(0);
      engine.setControlGroup("ours");
      const px = engine.camHome.panX;
      const py = engine.camHome.panY;

      if (t < 3.0) {
        const p = smoothstep(t / 3.0);
        engine.setCameraTarget({ yaw: lerp(0.0, 0.38, p), pitch: lerp(0.0, 0.11, p), zoom: lerp(1.1, 0.96, p), panX: px, panY: py });
        engine.setExplode(lerp(0.0, 0.38, p));
        engine.setInpaintReveal(lerp(1.0, 0.0, smoothstep(t / 2.2)));
      } else if (t < 4.5) {
        engine.setExplode(0.38);
        engine.setInpaintReveal(0.0);
        engine.setCameraTarget({ yaw: 0.38, pitch: 0.11, zoom: 0.96, panX: px, panY: py });
      } else if (t < 9.0) {
        const p = smoothstep((t - 4.5) / 4.5);
        engine.setExplode(0.38);
        engine.setInpaintReveal(p);
        engine.setCameraTarget({ yaw: lerp(0.38, -0.34, p), pitch: 0.10, zoom: 1.0, panX: px, panY: py });
      } else {
        const p = smoothstep((t - 9.0) / 4.0);
        engine.setExplode(lerp(0.38, 0.0, p));
        engine.setInpaintReveal(1.0);
        engine.setCameraTarget({ yaw: lerp(-0.34, 0.0, p), pitch: lerp(0.10, 0.0, p), zoom: lerp(1.0, 1.15, p), panX: px, panY: py });
      }
    },
  },

  zoom_detail_boost: {
    name: "缩放动态画质补强",
    duration: 11.0,
    update(t, engine) {
      engine.setReliefProgress(1.0);
      engine.setExplode(0);
      engine.setSplitEnabled(false);
      engine.setViewMode(0);
      engine.setControlGroup("ours");
      engine.setEnableSrBoost(true);

      const layout = engine.manifest?.layout || "standard";
      const bounds = engine.getPanBounds(2.8);
      // Focus on iconic Pavilion Bridge on 千里江山图 (right side) or center detail
      const targetPanX = layout === "wide-scroll" ? bounds.maxX * 0.62 : 0.0;
      const targetPanY = layout === "wide-scroll" ? -0.18 : (layout === "tall-scroll" ? -0.25 : 0.0);

      if (t < 4.0) {
        const p = smoothstep(t / 4.0);
        engine.setCameraTarget({
          yaw: lerp(0.0, 0.12, p),
          pitch: lerp(0.0, 0.03, p),
          zoom: lerp(1.15, 2.85, p),
          panX: lerp(engine.camHome.panX, targetPanX, p),
          panY: lerp(engine.camHome.panY, targetPanY, p),
        });
        engine.setLoupeVisible(false);
      } else if (t < 8.5) {
        const p = (t - 4.0) / 4.5;
        engine.setCameraTarget({
          yaw: 0.12 + Math.sin(p * Math.PI) * 0.06,
          pitch: 0.03,
          zoom: 2.85,
          panX: targetPanX + Math.sin(p * Math.PI) * 0.10,
          panY: targetPanY,
        });
        engine.setLoupeVisible(true);
      } else {
        const p = smoothstep((t - 8.5) / 2.5);
        engine.setLoupeVisible(false);
        engine.setCameraTarget({
          yaw: lerp(0.12, 0.0, p),
          pitch: lerp(0.03, 0.0, p),
          zoom: lerp(2.85, 1.15, p),
          panX: lerp(targetPanX, engine.camHome.panX, p),
          panY: lerp(targetPanY, engine.camHome.panY, p),
        });
      }
    },
  },

  ablation_showcase: {
    name: "三组算法卷帘对照",
    duration: 13.5,
    update(t, engine) {
      engine.setReliefProgress(1.0);
      engine.setExplode(0);
      engine.setSplitEnabled(true);
      engine.setRightConfig({ group: "ours", viewMode: 0 });

      const yaw = 0.26 * Math.sin((t / 13.5) * Math.PI * 2.0) + 0.10;
      engine.setCameraTarget({ yaw, pitch: 0.03, zoom: 1.35, panX: engine.camHome.panX, panY: engine.camHome.panY });

      if (t < 4.5) {
        const p = t / 4.5;
        engine.setLeftConfig({ group: "baseline", viewMode: 0 });
        engine.setSplitX(0.18 + 0.64 * smoothstep(Math.sin(p * Math.PI)));
      } else if (t < 9.0) {
        const p = (t - 4.5) / 4.5;
        engine.setLeftConfig({ group: "traditional", viewMode: 0 });
        engine.setSplitX(0.18 + 0.64 * smoothstep(Math.sin(p * Math.PI)));
      } else {
        const p = (t - 9.0) / 4.5;
        engine.setLeftConfig({ group: "ours", viewMode: 2 });
        engine.setSplitX(0.15 + 0.70 * smoothstep(Math.sin(p * Math.PI)));
      }
    },
  },
};
