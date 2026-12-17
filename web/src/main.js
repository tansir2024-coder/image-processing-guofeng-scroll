import "./style.css";
import { GuofengSceneEngine } from "./sceneEngine.js";

const $ = (id) => document.getElementById(id);

const canvas = $("gl-canvas");
const loupeCanvas = $("loupe-canvas");
const splitOverlay = $("split-overlay");
const splitLine = $("split-line");
const splitLabelLeft = $("split-label-left");
const splitLabelRight = $("split-label-right");
const minimapDock = $("minimap-dock");
const minimapTrack = $("minimap-track");
const minimapImg = $("minimap-img");
const minimapZones = $("minimap-zones");
const minimapViewport = $("minimap-viewport");
const zonePills = $("zone-pills");

let scenesList = [];
let currentManifest = null;
let loupeNorm = { x: 0.5, y: 0.5 };
let loupeVisibleState = false;
let lastZoneSig = "";

const ZONE_STATUS_CN = {
  unloaded: "休眠",
  "loading-base": "载入中",
  base: "3D基础",
  "loading-uhd": "升超清",
  uhd: "超清流式",
};

const engine = new GuofengSceneEngine(canvas, (info) => {
  $("t-fps").textContent = info.fps;
  $("t-angle").textContent = `${info.yawDeg}° / ${info.pitchDeg}°`;
  $("val-zoom").textContent = `${info.zoom.toFixed(2)}×`;
  $("val-lod").textContent = `${info.zoomBoostPct}%`;
  $("lod-bar").style.width = `${info.zoomBoostPct}%`;

  // Split-screen overlay sync
  if (info.splitEnabled) {
    splitOverlay.classList.remove("hidden");
    splitLine.style.left = `${info.splitX * 100}%`;
    updateSplitLabels();
  } else {
    splitOverlay.classList.add("hidden");
  }

  // Minimap viewport rectangle sync
  if (info.viewportRect && currentManifest) {
    const r = info.viewportRect;
    minimapViewport.style.left = `${r.u0 * 100}%`;
    minimapViewport.style.width = `${Math.max(4, (r.u1 - r.u0) * 100)}%`;
    minimapViewport.style.top = `${r.v0 * 100}%`;
    minimapViewport.style.height = `${Math.max(6, (r.v1 - r.v0) * 100)}%`;
  }

  // Partitioned Zone Streaming status pills sync (only update DOM when status changes)
  if (info.zones && info.zones.length) {
    const sig = info.zones.map((z) => z.status).join("|");
    if (sig !== lastZoneSig) {
      lastZoneSig = sig;
      renderZoneHud(info.zones);
    }
  }

  // Circular loupe sync
  if (info.loupeVisible) {
    loupeCanvas.classList.remove("hidden");
    if (info.activeCinematic) {
      loupeCanvas.style.left = "50%";
      loupeCanvas.style.top = "50%";
      engine.renderLoupe(loupeCanvas, 0.5, 0.5);
    } else {
      engine.renderLoupe(loupeCanvas, loupeNorm.x, loupeNorm.y);
    }
  } else if (!loupeVisibleState) {
    loupeCanvas.classList.add("hidden");
  }
});

function renderZoneHud(zones) {
  zonePills.innerHTML = "";
  minimapZones.innerHTML = "";
  zones.forEach((z) => {
    const pill = document.createElement("span");
    const cls = z.status === "uhd" ? "uhd" : z.status === "base" ? "base" : z.status.startsWith("loading") ? "loading" : "";
    pill.className = `zone-pill ${cls}`;
    pill.textContent = `Z${z.index + 1}:${ZONE_STATUS_CN[z.status] || z.status}`;
    zonePills.appendChild(pill);

    const box = document.createElement("div");
    box.className = `minimap-zone-box ${cls}`;
    box.style.left = `${z.u0 * 100}%`;
    box.style.width = `${(z.u1 - z.u0) * 100}%`;
    box.style.top = `${z.v0 * 100}%`;
    box.style.height = `${(z.v1 - z.v0) * 100}%`;
    minimapZones.appendChild(box);
  });
}

// ---- Interaction Mode Toggle (Pan vs Orbit) ----
function setModeUI(mode) {
  engine.setInteractionMode(mode);
  $("btn-mode-pan").classList.toggle("active", mode === "pan");
  $("btn-mode-orbit").classList.toggle("active", mode === "orbit");
  $("t-hint").textContent =
    mode === "pan"
      ? "左键平移漫游 · 右键旋转视角 · WASD平移 · 滚轮缩放 · 双击复位"
      : "左键旋转视角 · 右键平移漫游 · WASD平移 · 滚轮缩放 · 双击复位";
}
$("btn-mode-pan").addEventListener("click", () => setModeUI("pan"));
$("btn-mode-orbit").addEventListener("click", () => setModeUI("orbit"));

// ---- Interactive Minimap Click / Drag Scrubbing ----
let scrubbingMap = false;
function scrubFromEvent(e) {
  const rect = minimapTrack.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  engine.panToNormalized(nx, ny);
}
minimapTrack.addEventListener("pointerdown", (e) => {
  scrubbingMap = true;
  minimapTrack.setPointerCapture(e.pointerId);
  scrubFromEvent(e);
});
minimapTrack.addEventListener("pointermove", (e) => {
  if (scrubbingMap) scrubFromEvent(e);
});
minimapTrack.addEventListener("pointerup", () => (scrubbingMap = false));

// ---- Helper Labels ----
const MODE_NAMES = ["3D 立体", "原画平面", "水墨深度", "伪彩深度", "补全高亮", "CLPD 14类语义"];
const DSRC_NAMES = ["当前叠加组合", "基底1·ViT", "基底2·DepthPro", "基底3·SAM语义", "基底4·域桥接", "四基底GPU直融"];
const GROUP_NAMES = {
  ours: "完整方案",
  traditional: "对照B·传统修补",
  baseline: "对照A·单层无补全",
};

const COMPOSE_PRESETS = {
  optimal_fusion: {
    weights: { m1_vit: 0.35, m2_depthpro: 0.10, m3_semantic: 0.35, m4_domain_bridge: 0.20 },
    modifiers: ["clpd_sky_water", "clpd_tree_anchor", "clpd_arch_boost", "tm_void_prior", "tm_contact_order", "sanyuan_guided"],
  },
  teammate_classic: {
    weights: { m1_vit: 1.0, m2_depthpro: 0.0, m3_semantic: 0.0, m4_domain_bridge: 0.0 },
    modifiers: ["tm_void_prior", "tm_ink_prior", "tm_contact_order"],
  },
  ours_semantic_v3: {
    weights: { m1_vit: 0.30, m2_depthpro: 0.15, m3_semantic: 0.55, m4_domain_bridge: 0.0 },
    modifiers: ["sanyuan_guided"],
  },
  academic_clpd_bridge: {
    weights: { m1_vit: 0.45, m2_depthpro: 0.0, m3_semantic: 0.15, m4_domain_bridge: 0.40 },
    modifiers: ["clpd_sky_water", "clpd_tree_anchor", "clpd_arch_boost", "sanyuan_guided"],
  },
  raw_baseline: {
    weights: { m1_vit: 1.0, m2_depthpro: 0.0, m3_semantic: 0.0, m4_domain_bridge: 0.0 },
    modifiers: [],
  },
};

function updateSplitLabels() {
  const fmt = (cfg) => {
    const ds = cfg.depthSource ?? 0;
    if (cfg.viewMode === 2 || cfg.viewMode === 3) {
      return `${DSRC_NAMES[ds]} · ${MODE_NAMES[cfg.viewMode]}`;
    }
    if (cfg.viewMode === 0 && ds > 0) {
      return `${DSRC_NAMES[ds]} (3D)`;
    }
    return cfg.viewMode === 0 ? GROUP_NAMES[cfg.group] : MODE_NAMES[cfg.viewMode];
  };
  splitLabelLeft.textContent = fmt(engine.state.leftConfig);
  splitLabelRight.textContent = fmt(engine.state.rightConfig);
}

// ---- Scroll Unfurl Opening Animation ----
function playScrollCurtain(titleText) {
  const curtain = $("scroll-curtain");
  $("curtain-title").textContent = titleText || "山水长卷";
  curtain.classList.remove("hidden", "open");
  engine.setReliefProgress(0.0);
  requestAnimationFrame(() => {
    setTimeout(() => {
      curtain.classList.add("open");
      engine.state.targetRelief = 1.0;
    }, 280);
    setTimeout(() => {
      curtain.classList.add("hidden");
    }, 1750);
  });
}

// ---- Load Scenes & Health ----
async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const badge = $("gpu-badge");
    if (data.cuda) {
      const shortName = data.device.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "");
      badge.textContent = `${shortName} · ${data.vramGB}GB CUDA`;
    } else {
      badge.textContent = "CPU 模式";
    }
  } catch {
    $("gpu-badge").textContent = "本地离线预览";
  }
}

async function loadScenesList(selectId = null) {
  const res = await fetch("/api/scenes");
  const data = await res.json();
  scenesList = data.scenes || [];
  // Prefer 千里江山图 first if present
  scenesList.sort((a, b) => {
    const rank = (id) => (id.includes("qianli") ? 0 : id.includes("xishan") ? 1 : id.includes("zaochun") ? 2 : 3);
    return rank(a.id) - rank(b.id);
  });

  const sel = $("scene-select");
  sel.innerHTML = "";
  scenesList.forEach((sc) => {
    const opt = document.createElement("option");
    opt.value = sc.id;
    opt.textContent = sc.title;
    sel.appendChild(opt);
  });
  if (scenesList.length === 0) {
    $("loading-text").textContent = "未找到预处理场景，请先运行 build_samples.py 或点击右上角「上传古画」。";
    return;
  }
  const target = selectId ? scenesList.find((s) => s.id === selectId) || scenesList[0] : scenesList[0];
  sel.value = target.id;
  await activateScene(target, true);
}

async function activateScene(manifest, withCurtain = false) {
  $("loading-mask").classList.remove("hidden");
  $("loading-text").textContent = `正在流式载入「${manifest.title}」(${manifest.width}×${manifest.height} · ${manifest.zones.length} 分区)...`;
  currentManifest = manifest;
  lastZoneSig = "";

  try {
    await engine.loadScene(manifest);
    $("scene-title").textContent = manifest.title;
    $("scene-subtitle").textContent = manifest.subtitle;

    // Configure minimap aspect ratio accurately for wide, tall, and portrait paintings
    const base = manifest.baseUrl || `/assets/scenes/${manifest.id}`;
    minimapImg.src = `${base}/${manifest.overview.image}`;
    minimapDock.classList.remove("hidden");
    if (manifest.aspect < 0.92) {
      minimapTrack.classList.add("tall");
      const h = 152;
      minimapTrack.style.height = `${h}px`;
      minimapTrack.style.width = `${Math.max(72, Math.round(h * manifest.aspect))}px`;
    } else {
      minimapTrack.classList.remove("tall");
      const h = manifest.layout === "wide-scroll" ? 68 : 88;
      minimapTrack.style.height = `${h}px`;
      minimapTrack.style.width = `${Math.min(480, Math.max(120, Math.round(h * manifest.aspect)))}px`;
    }

    const m = manifest.metrics || {};
    const t = m.timings || {};
    const mods = manifest.models || {};
    $("t-metrics").textContent =
      `原图: ${manifest.width}×${manifest.height} | 分区: ${m.zoneCount || 1} | 深度: ${mods.depth || "-"} | 补全: ${mods.inpaint || "-"} | 峰值显存: ${m.peakVramMB ?? "-"}MB`;
    syncComposableUIFromManifest(manifest);
    $("loading-mask").classList.add("hidden");
    if (withCurtain) playScrollCurtain(manifest.title.split("·")[0].trim());
  } catch (err) {
    console.error(err);
    $("loading-text").textContent = `场景加载失败: ${err.message}`;
  }
}

// ---- Bind UI Controls ----
$("scene-select").addEventListener("change", (e) => {
  const sc = scenesList.find((s) => s.id === e.target.value);
  if (sc) activateScene(sc, true);
});

$("btn-scroll-intro").addEventListener("click", () => {
  if (currentManifest) playScrollCurtain(currentManifest.title.split("·")[0].trim());
  engine.playCinematic("scroll_intro");
});

$("btn-toggle-panel").addEventListener("click", () => {
  const panel = $("control-panel");
  panel.classList.toggle("collapsed");
  $("btn-toggle-panel").textContent = panel.classList.contains("collapsed") ? "◂" : "▸";
});

$("view-mode-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-view]");
  if (!btn) return;
  document.querySelectorAll("#view-mode-btns button[data-view]").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  engine.setViewMode(parseInt(btn.dataset.view, 10));
});

$("btn-reset-cam").addEventListener("click", () => {
  engine.stopCinematic();
  engine.resetCamera();
});

$("group-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-group]");
  if (!btn) return;
  document.querySelectorAll("#group-btns button").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  engine.setControlGroup(btn.dataset.group);
});

function parsePresetVal(val) {
  const parts = val.split(":");
  return {
    group: parts[0] || "ours",
    viewMode: parseInt(parts[1] || "0", 10),
    depthSource: parseInt(parts[2] || "0", 10),
  };
}

// ---- Composable / Stackable Function Workbench (Ours + Teammate + CLPD + DomainBridge) ----
function setDepthSourceUI(dsrc) {
  engine.setDepthSource(dsrc);
  document.querySelectorAll("#depth-method-btns button").forEach((b) => {
    b.classList.toggle("active", parseInt(b.dataset.dsrc, 10) === dsrc);
  });
}

$("depth-method-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-dsrc]");
  if (!btn) return;
  setDepthSourceUI(parseInt(btn.dataset.dsrc, 10));
});

function readBaseWeights() {
  return {
    m1_vit: parseFloat($("rng-w1").value),
    m2_depthpro: parseFloat($("rng-w2").value),
    m3_semantic: parseFloat($("rng-w3").value),
    m4_domain_bridge: parseFloat($("rng-w4").value),
  };
}

function readEnabledModifiers() {
  return Array.from(document.querySelectorAll(".chk-mod"))
    .filter((el) => el.checked)
    .map((el) => el.dataset.mod);
}

function syncFusionSliders(switchToLiveGpu = true) {
  const w = readBaseWeights();
  const s = Math.max(1e-4, w.m1_vit + w.m2_depthpro + w.m3_semantic + w.m4_domain_bridge);
  $("val-w1").textContent = `${Math.round((w.m1_vit / s) * 100)}%`;
  $("val-w2").textContent = `${Math.round((w.m2_depthpro / s) * 100)}%`;
  $("val-w3").textContent = `${Math.round((w.m3_semantic / s) * 100)}%`;
  $("val-w4").textContent = `${Math.round((w.m4_domain_bridge / s) * 100)}%`;
  engine.setFusionWeights(w.m1_vit, w.m2_depthpro, w.m3_semantic, w.m4_domain_bridge);
  if (switchToLiveGpu) {
    setDepthSourceUI(5); // 165FPS live GPU 4-estimator preview!
  }
}

function applyPresetToControls(presetKey, autoRun = false) {
  const p = COMPOSE_PRESETS[presetKey];
  if (!p) return;
  $("rng-w1").value = p.weights.m1_vit;
  $("rng-w2").value = p.weights.m2_depthpro;
  $("rng-w3").value = p.weights.m3_semantic;
  $("rng-w4").value = p.weights.m4_domain_bridge;
  syncFusionSliders(false);
  const modSet = new Set(p.modifiers);
  document.querySelectorAll(".chk-mod").forEach((el) => {
    el.checked = modSet.has(el.dataset.mod);
  });
  if (autoRun) runComposableDepth(false, presetKey);
}

function syncComposableUIFromManifest(manifest) {
  const ac = manifest?.activeComposition;
  if (!ac) {
    applyPresetToControls("optimal_fusion", false);
    return;
  }
  const w = ac.weights || COMPOSE_PRESETS.optimal_fusion.weights;
  $("rng-w1").value = w.m1_vit ?? 0.35;
  $("rng-w2").value = w.m2_depthpro ?? 0.10;
  $("rng-w3").value = w.m3_semantic ?? 0.35;
  $("rng-w4").value = w.m4_domain_bridge ?? 0.20;
  syncFusionSliders(false);
  const modSet = new Set(ac.modifiers || []);
  document.querySelectorAll(".chk-mod").forEach((el) => {
    el.checked = modSet.has(el.dataset.mod);
  });
  if (ac.preset && COMPOSE_PRESETS[ac.preset]) {
    $("sel-compose-preset").value = ac.preset;
  }
  $("compose-badge").textContent = `${modSet.size} 函数激活`;
}

async function runComposableDepth(rebuildLayers = false, presetKey = "custom") {
  if (!currentManifest) return;
  const badge = $("compose-badge");
  const statusEl = $("compose-status");
  const btnApply = $("btn-compose-apply");
  const btnBake = $("btn-compose-bake");
  const weights = readBaseWeights();
  const modifiers = readEnabledModifiers();

  badge.textContent = rebuildLayers ? "烘焙5层中..." : "叠加计算中...";
  badge.classList.add("busy");
  btnApply.disabled = true;
  btnBake.disabled = true;
  statusEl.textContent = rebuildLayers
    ? `正在用 ${modifiers.length} 个叠加函数重算深度并 LaMa 烘焙 5 层立体模型...`
    : `正在实时叠加 ${modifiers.length} 个函数（${modifiers.join(" → ") || "原始基底"}）...`;

  try {
    const res = await fetch(`/api/scenes/${currentManifest.id}/compose-depth`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset: presetKey,
        weights,
        modifiers,
        scribbles: scribblePoints,
        rebuildLayers,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    await engine.reloadBakedDepthTextures(rebuildLayers);
    setDepthSourceUI(0); // Show newly composed depth immediately!
    badge.textContent = `${modifiers.length} 函数 · ${Math.round(data.elapsedMs)}ms`;
    statusEl.textContent = rebuildLayers
      ? `✅ 5层立体模型已用当前组合重新烘焙 (${(data.elapsedMs / 1000).toFixed(1)}s，更新 ${data.zoneCount} 分区)！`
      : `✅ 实时叠加完成 (${Math.round(data.elapsedMs)}ms)！开启下方「左右卷帘对照」可与任意单法同屏对比`;
  } catch (err) {
    badge.textContent = "失败";
    statusEl.textContent = `叠加计算失败: ${err.message}`;
  } finally {
    badge.classList.remove("busy");
    btnApply.disabled = false;
    btnBake.disabled = false;
  }
}

["rng-w1", "rng-w2", "rng-w3", "rng-w4"].forEach((id) => $(id).addEventListener("input", () => syncFusionSliders(true)));
$("sel-compose-preset").addEventListener("change", (e) => applyPresetToControls(e.target.value, true));
$("btn-compose-apply").addEventListener("click", () => runComposableDepth(false, "custom"));
$("btn-compose-bake").addEventListener("click", () => runComposableDepth(true, "custom"));

// ---- Route 3b: Interactive Sparse Scribble Depth Brush ----
const scribbleCanvas = $("scribble-canvas");
const scribbleCtx = scribbleCanvas.getContext("2d");
let scribbleActive = false;
let brushDepth = 0.90;
let scribblePoints = [];

function resizeScribbleCanvas() {
  scribbleCanvas.width = scribbleCanvas.clientWidth || window.innerWidth;
  scribbleCanvas.height = scribbleCanvas.clientHeight || window.innerHeight;
}
window.addEventListener("resize", resizeScribbleCanvas);

function drawScribbleOverlay(clientX, clientY, targetDepth) {
  const rect = scribbleCanvas.getBoundingClientRect();
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  const color =
    targetDepth >= 0.75
      ? "rgba(235, 92, 74, 0.72)"
      : targetDepth >= 0.35
      ? "rgba(238, 198, 104, 0.72)"
      : "rgba(96, 186, 178, 0.72)";
  scribbleCtx.fillStyle = color;
  scribbleCtx.beginPath();
  scribbleCtx.arc(x, y, 13, 0, Math.PI * 2);
  scribbleCtx.fill();
}

$("chk-scribble").addEventListener("change", (e) => {
  scribbleActive = e.target.checked;
  $("scribble-tools").classList.toggle("hidden", !scribbleActive);
  scribbleCanvas.classList.toggle("hidden", !scribbleActive);
  if (scribbleActive) resizeScribbleCanvas();
});

$("brush-level-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-bdepth]");
  if (!btn) return;
  document.querySelectorAll("#brush-level-btns button").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  brushDepth = parseFloat(btn.dataset.bdepth);
});

let paintingBrush = false;
function recordBrushStroke(e) {
  const rect = scribbleCanvas.getBoundingClientRect();
  const sx = (e.clientX - rect.left) / rect.width;
  const sy = (e.clientY - rect.top) / rect.height;
  const uv = engine.screenToScrollUv(sx, sy);
  scribblePoints.push({ x: uv.x, y: uv.y, radius: 0.035, targetDepth: brushDepth });
  drawScribbleOverlay(e.clientX, e.clientY, brushDepth);
  $("scribble-status").textContent = `已采集 ${scribblePoints.length} 笔深度引导，点击「应用笔刷传播」生效`;
}

scribbleCanvas.addEventListener("pointerdown", (e) => {
  if (!scribbleActive) return;
  paintingBrush = true;
  scribbleCanvas.setPointerCapture(e.pointerId);
  recordBrushStroke(e);
});
scribbleCanvas.addEventListener("pointermove", (e) => {
  if (!paintingBrush) return;
  recordBrushStroke(e);
});
scribbleCanvas.addEventListener("pointerup", () => (paintingBrush = false));

$("btn-clear-scribble").addEventListener("click", () => {
  scribblePoints = [];
  scribbleCtx.clearRect(0, 0, scribbleCanvas.width, scribbleCanvas.height);
  $("scribble-status").textContent = "已清除笔迹";
});

$("btn-apply-scribble").addEventListener("click", async () => {
  if (!currentManifest) return;
  $("scribble-status").textContent = "正在沿墨线边缘扩散重算深度...";
  try {
    const fw = engine.state.fusionWeights;
    const res = await fetch(`/api/scenes/${currentManifest.id}/scribble-refine`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scribbles: scribblePoints, w1: fw.w1, w2: fw.w2, w3: fw.w3 }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    await engine.reloadBakedDepthTextures();
    setDepthSourceUI(0); // Show newly baked scribble-refined depth!
    scribblePoints = [];
    scribbleCtx.clearRect(0, 0, scribbleCanvas.width, scribbleCanvas.height);
    $("scribble-status").textContent = `传播完成 (${data.elapsedMs} ms，更新 ${data.updatedZones} 分区)！`;
  } catch (err) {
    $("scribble-status").textContent = `传播失败: ${err.message}`;
  }
});

$("chk-split").addEventListener("change", (e) => {
  const on = e.target.checked;
  $("split-selectors").classList.toggle("hidden", !on);
  engine.setLeftConfig(parsePresetVal($("sel-left").value));
  engine.setRightConfig(parsePresetVal($("sel-right").value));
  engine.setSplitEnabled(on);
  updateSplitLabels();
});

$("sel-left").addEventListener("change", (e) => {
  engine.setLeftConfig(parsePresetVal(e.target.value));
  updateSplitLabels();
});

$("sel-right").addEventListener("change", (e) => {
  engine.setRightConfig(parsePresetVal(e.target.value));
  updateSplitLabels();
});

let draggingSplit = false;
splitLine.addEventListener("pointerdown", (e) => {
  e.stopPropagation();
  draggingSplit = true;
  splitLine.setPointerCapture(e.pointerId);
});
splitLine.addEventListener("pointermove", (e) => {
  if (!draggingSplit) return;
  engine.setSplitX(e.clientX / window.innerWidth);
  splitLine.style.left = `${engine.state.splitX * 100}%`;
});
splitLine.addEventListener("pointerup", () => (draggingSplit = false));

$("rng-depth").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-depth").textContent = v.toFixed(2);
  engine.setDepthScale(v);
});

$("rng-explode").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-explode").textContent = `${Math.round((v / 0.6) * 100)}%`;
  engine.setExplode(v);
});

$("rng-reveal").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-reveal").textContent = `${Math.round(v * 100)}%`;
  engine.setInpaintReveal(v);
});

$("btn-demo-growth").addEventListener("click", () => engine.playCinematic("explode_growth"));
$("chk-sr").addEventListener("change", (e) => engine.setEnableSrBoost(e.target.checked));

$("chk-loupe").addEventListener("change", (e) => {
  loupeVisibleState = e.target.checked;
  engine.setLoupeVisible(loupeVisibleState);
  loupeCanvas.classList.toggle("hidden", !loupeVisibleState);
});

canvas.addEventListener("pointermove", (e) => {
  const rect = canvas.getBoundingClientRect();
  loupeNorm.x = (e.clientX - rect.left) / rect.width;
  loupeNorm.y = (e.clientY - rect.top) / rect.height;
  if (loupeVisibleState && !engine.activeCinematic) {
    loupeCanvas.style.left = `${e.clientX}px`;
    loupeCanvas.style.top = `${e.clientY}px`;
  }
});

// 4060 Local On-Demand ROI Super-Resolution
$("btn-roi-boost").addEventListener("click", async () => {
  const modal = $("roi-modal");
  const meta = $("roi-meta");
  const beforeImg = $("roi-before");
  const afterImg = $("roi-after");
  const scanline = $("roi-scanline");

  const cropDataUrl = engine.captureCenterRoiDataUrl(360);
  beforeImg.src = cropDataUrl;
  afterImg.src = cropDataUrl;
  meta.textContent = "正在调用本地 RTX 4060 CUDA 超分精修接口...";
  modal.classList.remove("hidden");

  try {
    const res = await fetch("/api/enhance-roi", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ imageBase64: cropDataUrl, scale: 2 }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    afterImg.src = data.imageBase64;
    meta.textContent = `精修完成 · 引擎: ${data.backend} | 输出: ${data.width}×${data.height} (${data.scale}×) | 4060 耗时: ${data.elapsedMs} ms`;
    scanline.classList.remove("scanning");
    void scanline.offsetWidth;
    scanline.classList.add("scanning");
  } catch (err) {
    meta.textContent = `精修失败: ${err.message}`;
  }
});
$("btn-close-roi").addEventListener("click", () => $("roi-modal").classList.add("hidden"));

// Atmosphere & Lighting
$("chk-mist").addEventListener("change", (e) => (engine.state.enableMist = e.target.checked));
$("chk-life").addEventListener("change", (e) => (engine.state.enableLife = e.target.checked));
$("chk-water").addEventListener("change", (e) => (engine.state.enableWater = e.target.checked));
$("chk-aerial").addEventListener("change", (e) => (engine.state.enableAerial = e.target.checked));
$("chk-hover").addEventListener("change", (e) => (engine.state.hoverParallax = e.target.checked));
$("chk-dof").addEventListener("change", (e) => {
  engine.state.enableDof = e.target.checked;
  $("dof-row").classList.toggle("hidden", !e.target.checked);
});
$("rng-focus").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-focus").textContent = v.toFixed(2);
  engine.state.focusDepth = v;
});

$("btn-academic-mode").addEventListener("click", () => {
  const turnOnAcademic = engine.state.enableMist || engine.state.enableLife || engine.state.enableWater;
  const val = !turnOnAcademic;
  ["chk-mist", "chk-life", "chk-water", "chk-aerial"].forEach((id) => ($(id).checked = val));
  engine.state.enableMist = val;
  engine.state.enableLife = val;
  engine.state.enableWater = val;
  engine.state.enableAerial = val;
  engine.setLightingMode(0);
  document.querySelectorAll("#light-btns button").forEach((b) => b.classList.toggle("active", b.dataset.light === "0"));
  $("btn-academic-mode").textContent = val ? "学术纯净" : "恢复国风意境";
});

$("light-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-light]");
  if (!btn) return;
  document.querySelectorAll("#light-btns button").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  engine.setLightingMode(parseInt(btn.dataset.light, 10));
});

$("btn-contour").addEventListener("click", () => engine.triggerContourScan());

// Cinematics
$("cine-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-cine]");
  if (!btn) return;
  engine.playCinematic(btn.dataset.cine);
});
$("btn-stop-cine").addEventListener("click", () => engine.stopCinematic());

// Pure Cinema Mode (H key)
function toggleCinemaMode() {
  const active = document.body.classList.toggle("cinema-mode");
  $("cinema-hint").classList.toggle("hidden", !active);
}
$("btn-cinema").addEventListener("click", toggleCinemaMode);
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "h" || e.key === "H") toggleCinemaMode();
  if (e.key === "r" || e.key === "R") engine.resetCamera();
});

// 60FPS Video Recording
$("btn-record").addEventListener("click", () => {
  const btn = $("btn-record");
  if (!engine.isRecording) {
    engine.startRecording(() => {
      btn.classList.remove("recording");
      btn.textContent = "● 录制 60FPS";
    });
    btn.classList.add("recording");
    btn.textContent = "■ 停止并保存";
  } else {
    engine.stopRecording();
  }
});

// Custom Painting Upload Modal
$("btn-upload").addEventListener("click", () => $("upload-modal").classList.remove("hidden"));
$("btn-close-upload").addEventListener("click", () => $("upload-modal").classList.add("hidden"));

$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("inp-file").files[0];
  if (!file) return;

  const submitBtn = $("btn-submit-upload");
  const progWrap = $("upload-progress-wrap");
  const progBar = $("upload-progress-bar");
  const progMsg = $("upload-progress-msg");

  submitBtn.disabled = true;
  progWrap.classList.remove("hidden");
  progBar.style.width = "5%";
  progMsg.textContent = "正在上传至本地 4060 服务...";

  const fd = new FormData();
  fd.append("file", file);
  fd.append("title", $("inp-title").value || "自定义山水长卷");
  fd.append("style", $("inp-style").value);
  fd.append("num_layers", $("inp-layers").value);
  fd.append("dilation_px", $("inp-dilation").value);

  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const { jobId, sceneId } = await res.json();

    const timer = setInterval(async () => {
      const jr = await fetch(`/api/jobs/${jobId}`);
      const job = await jr.json();
      progBar.style.width = `${Math.round((job.progress || 0) * 100)}%`;
      progMsg.textContent = job.message || job.stage;

      if (job.status === "done") {
        clearInterval(timer);
        submitBtn.disabled = false;
        $("upload-modal").classList.add("hidden");
        progWrap.classList.add("hidden");
        await loadScenesList(sceneId);
      } else if (job.status === "error") {
        clearInterval(timer);
        submitBtn.disabled = false;
        progMsg.textContent = `处理出错: ${job.message}`;
      }
    }, 600);
  } catch (err) {
    submitBtn.disabled = false;
    progMsg.textContent = `上传失败: ${err.message}`;
  }
});

// Expose engine cleanly for automated visual inspection & debugging
window.__guofengEngine = engine;

// ---- Bootstrap ----
fetchHealth();
loadScenesList();
