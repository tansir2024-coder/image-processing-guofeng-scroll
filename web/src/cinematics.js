/**
 * Cinematic camera choreography presets for 60FPS showcase video recording.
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
    name: "长卷入画总览",
    duration: 12.0,
    update(t, engine) {
      // 0..2.2s: 2D paper rises smoothly into 3D relief
      if (t < 2.2) {
        const p = smoothstep(t / 2.2);
        engine.setReliefProgress(p);
        engine.setCameraTarget({ yaw: lerp(-0.08, 0.0, p), pitch: 0.02, zoom: lerp(0.88, 1.08, p), panX: 0, panY: 0 });
        engine.setExplode(0);
        engine.setSplitEnabled(false);
        engine.setViewMode(0);
      } else if (t < 6.5) {
        // 2.2..6.5s: Sweeping parallax orbit + depth contour pulse
        const p = (t - 2.2) / 4.3;
        engine.setReliefProgress(1.0);
        engine.setCameraTarget({
          yaw: Math.sin(p * Math.PI * 1.5) * 0.28,
          pitch: Math.sin(p * Math.PI) * 0.09,
          zoom: lerp(1.08, 1.35, smoothstep(p)),
          panX: Math.sin(p * Math.PI) * 0.08,
          panY: 0.02,
        });
        if (p > 0.25 && p < 0.75) {
          engine.setContourPulse(((p - 0.25) / 0.5) * 1.25 - 0.1);
        } else {
          engine.setContourPulse(-0.3);
        }
      } else {
        // 6.5..12.0s: Glide smoothly back with rack focus
        const p = smoothstep((t - 6.5) / 5.5);
        engine.setContourPulse(-0.3);
        engine.setCameraTarget({
          yaw: lerp(-0.28, 0.0, p),
          pitch: lerp(0.02, 0.0, p),
          zoom: lerp(1.35, 1.05, p),
          panX: lerp(0.0, 0.0, p),
          panY: 0,
        });
      }
    },
  },

  wide_parallax: {
    name: "大角度视差漫游",
    duration: 10.5,
    update(t, engine) {
      const p = t / 10.5;
      engine.setReliefProgress(1.0);
      engine.setExplode(0);
      engine.setSplitEnabled(false);
      engine.setViewMode(0);
      engine.setControlGroup("ours");
      const yaw = Math.sin(p * Math.PI * 2.0) * 0.36; // +/- 21 deg large-angle sweep
      const pitch = Math.sin(p * Math.PI * 4.0) * 0.08;
      const zoom = 1.15 + 0.22 * Math.sin(p * Math.PI);
      const panX = -Math.sin(p * Math.PI * 2.0) * 0.12;
      engine.setCameraTarget({ yaw, pitch, zoom, panX, panY: 0.01 });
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

      if (t < 3.0) {
        // Swing to oblique 3/4 view and explode layers apart
        const p = smoothstep(t / 3.0);
        engine.setCameraTarget({ yaw: lerp(0.0, 0.40, p), pitch: lerp(0.0, 0.12, p), zoom: lerp(1.05, 0.92, p), panX: 0, panY: 0 });
        engine.setExplode(lerp(0.0, 0.42, p));
        engine.setInpaintReveal(lerp(1.0, 0.0, smoothstep(t / 2.2)));
      } else if (t < 4.5) {
        // Hold to clearly show black occlusion holes behind foreground mountains
        engine.setExplode(0.42);
        engine.setInpaintReveal(0.0);
        engine.setCameraTarget({ yaw: 0.40, pitch: 0.12, zoom: 0.92, panX: 0, panY: 0 });
      } else if (t < 9.0) {
        // Animate LaMa ink growth synthesis from 0 -> 1 while slowly rotating
        const p = smoothstep((t - 4.5) / 4.5);
        engine.setExplode(0.42);
        engine.setInpaintReveal(p);
        engine.setCameraTarget({ yaw: lerp(0.40, -0.34, p), pitch: 0.10, zoom: 0.96, panX: 0, panY: 0 });
      } else {
        // Collapse layers back seamlessly into unified 3D painting
        const p = smoothstep((t - 9.0) / 4.0);
        engine.setExplode(lerp(0.42, 0.0, p));
        engine.setInpaintReveal(1.0);
        engine.setCameraTarget({ yaw: lerp(-0.34, 0.0, p), pitch: lerp(0.10, 0.0, p), zoom: lerp(0.96, 1.08, p), panX: 0, panY: 0 });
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

      if (t < 4.0) {
        // Push deeply into midground pavilion / detail area
        const p = smoothstep(t / 4.0);
        engine.setCameraTarget({
          yaw: lerp(0.0, 0.14, p),
          pitch: lerp(0.0, 0.04, p),
          zoom: lerp(1.05, 2.85, p),
          panX: lerp(0.0, -0.22, p),
          panY: lerp(0.0, 0.04, p),
        });
        engine.setLoupeVisible(false);
      } else if (t < 8.5) {
        // Show Guofeng circular magnifier comparing raw vs dynamic SR
        const p = (t - 4.0) / 4.5;
        engine.setCameraTarget({
          yaw: 0.14 + Math.sin(p * Math.PI) * 0.06,
          pitch: 0.04,
          zoom: 2.85,
          panX: -0.22 + Math.sin(p * Math.PI) * 0.08,
          panY: 0.04,
        });
        engine.setLoupeVisible(true);
      } else {
        const p = smoothstep((t - 8.5) / 2.5);
        engine.setLoupeVisible(false);
        engine.setCameraTarget({
          yaw: lerp(0.14, 0.0, p),
          pitch: lerp(0.04, 0.0, p),
          zoom: lerp(2.85, 1.05, p),
          panX: lerp(-0.22, 0.0, p),
          panY: lerp(0.04, 0.0, p),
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

      // Keep camera angled so occlusion artifacts in Baseline & Traditional are unmistakable
      const yaw = 0.28 * Math.sin((t / 13.5) * Math.PI * 2.0) + 0.12;
      engine.setCameraTarget({ yaw, pitch: 0.04, zoom: 1.32, panX: 0.0, panY: 0.0 });

      if (t < 4.5) {
        // Compare Baseline Single Mesh (left) vs Ours (right)
        const p = (t / 4.5);
        engine.setLeftConfig({ group: "baseline", viewMode: 0 });
        engine.setSplitX(0.18 + 0.64 * smoothstep(Math.sin(p * Math.PI)));
      } else if (t < 9.0) {
        // Compare Traditional OpenCV Inpainting (left) vs Ours (right)
        const p = (t - 4.5) / 4.5;
        engine.setLeftConfig({ group: "traditional", viewMode: 0 });
        engine.setSplitX(0.18 + 0.64 * smoothstep(Math.sin(p * Math.PI)));
      } else {
        // Compare Ink Depth Map (left) vs Ours 3D (right)
        const p = (t - 9.0) / 4.5;
        engine.setLeftConfig({ group: "ours", viewMode: 2 });
        engine.setSplitX(0.15 + 0.70 * smoothstep(Math.sin(p * Math.PI)));
      }
    },
  },
};
