import "./style.css";
import { GuofengSceneEngine } from "./sceneEngine.js";

const $ = (id) => document.getElementById(id);

const canvas = $("gl-canvas");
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
let currentVersion = "latest";
let currentManifest = null;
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
const DSRC_NAMES = ["v7 逐层拼接", "v7 融合原始", "全局粗融合"];
const RSTYLE_NAMES = ["连续立体图", "苹果式分层", "2.5D 锐利断层"];
const GROUP_NAMES = {
  ours: "生成补全",
  traditional: "对照B·传统修补",
  baseline: "对照A·单层无补全",
};

const COMPOSE_PRESETS = {
  optimal_fusion: {
    weights: { m1_vit: 1.0 },
    modifiers: ["clpd_sky_water", "clpd_tree_anchor", "clpd_arch_boost"],
  },
  teammate_classic: {
    weights: { m1_vit: 1.0 },
    modifiers: ["tm_void_prior", "tm_ink_prior", "tm_contact_order"],
  },
  clpd_semantic_only: {
    weights: { m1_vit: 1.0 },
    modifiers: ["clpd_sky_water", "clpd_tree_anchor", "clpd_arch_boost"],
  },
  raw_baseline: {
    weights: { m1_vit: 1.0 },
    modifiers: [],
  },
};

function updateSplitLabels() {
  const fmt = (cfg) => {
    const ds = cfg.depthSource ?? 0;
    const rs = cfg.renderStyle ?? engine.state.renderStyle;
    if (cfg.viewMode === 2 || cfg.viewMode === 3) {
      return `${DSRC_NAMES[ds] || "深度"} · ${MODE_NAMES[cfg.viewMode]}`;
    }
    if (cfg.viewMode === 0) {
      return cfg.group === "ours" ? RSTYLE_NAMES[rs] : GROUP_NAMES[cfg.group];
    }
    return MODE_NAMES[cfg.viewMode];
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

async function loadVersionsList() {
  const vsel = $("version-select");
  if (!vsel) return;
  try {
    const res = await fetch("/api/versions");
    const data = await res.json();
    const list = data.versions || [];
    vsel.innerHTML = "";
    list.forEach((v) => {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = v.label;
      if (v.notes) opt.title = v.notes;
      vsel.appendChild(opt);
    });
    vsel.value = currentVersion;
  } catch {
    vsel.innerHTML = `<option value="latest">✨ 最新版</option>`;
  }
}

async function loadScenesList(selectId = null, versionId = null) {
  if (versionId) currentVersion = versionId;
  const q = currentVersion && currentVersion !== "latest" ? `?version=${encodeURIComponent(currentVersion)}` : "";
  const res = await fetch(`/api/scenes${q}`);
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
  const preferId = selectId || (currentManifest ? currentManifest.id : null);
  const target = preferId ? scenesList.find((s) => s.id === preferId) || scenesList[0] : scenesList[0];
  sel.value = target.id;
  await activateScene(target, !selectId && currentVersion === "latest");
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

const versionSel = $("version-select");
if (versionSel) {
  versionSel.addEventListener("change", (e) => {
    const prevId = currentManifest ? currentManifest.id : null;
    loadScenesList(prevId, e.target.value);
  });
}

$("btn-toggle-panel").addEventListener("click", () => {
  const panel = $("control-panel");
  panel.classList.toggle("collapsed");
  $("btn-toggle-panel").textContent = panel.classList.contains("collapsed") ? "◂" : "▸";
});

$("view-mode-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (!btn) return;
  if (btn.dataset.action === "reset") {
    engine.stopCinematic();
    engine.resetCamera();
    return;
  }
  if (btn.dataset.view === undefined) return;
  document.querySelectorAll("#view-mode-btns button[data-view]").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  engine.setViewMode(parseInt(btn.dataset.view, 10));
});

function parsePresetVal(val) {
  const parts = val.split(":");
  return {
    group: parts[0] || "ours",
    viewMode: parseInt(parts[1] || "0", 10),
    depthSource: parseInt(parts[2] || "0", 10),
    renderStyle: parts[3] !== undefined ? parseInt(parts[3], 10) : engine.state.renderStyle,
  };
}

// ---- Render Style Switcher (v8 True-Depth LDI vs Apple Cutout vs Legacy 2.5D Slots vs Single Continuous) ----
function setRenderStyleUI(style) {
  engine.setRenderStyle(style);
  document.querySelectorAll("#render-style-btns button").forEach((b) => {
    b.classList.toggle("active", parseInt(b.dataset.rstyle, 10) === style);
  });
  if (style === 3) {
    $("rng-gap").value = 0.0;
    $("val-gap").textContent = "0.00";
    engine.setLayerGap(0.0);
    $("rng-depth").value = 0.44;
    $("val-depth").textContent = "0.44";
    engine.setDepthScale(0.44);
  } else if (style === 1) {
    $("rng-gap").value = 0.20;
    $("val-gap").textContent = "0.20";
    engine.setLayerGap(0.20);
    $("rng-local-relief").value = 0.0;
    $("val-local-relief").textContent = "0%";
    engine.setLocalRelief(0.0);
  } else if (style === 2) {
    $("rng-gap").value = 0.14;
    $("val-gap").textContent = "0.14";
    engine.setLayerGap(0.14);
    $("rng-local-relief").value = 0.45;
    $("val-local-relief").textContent = "45%";
    engine.setLocalRelief(0.45);
    $("rng-depth").value = 0.36;
    $("val-depth").textContent = "0.36";
    engine.setDepthScale(0.36);
  }
}

$("render-style-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-rstyle]");
  if (!btn) return;
  setRenderStyleUI(parseInt(btn.dataset.rstyle, 10));
});

$("rng-gap").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-gap").textContent = v.toFixed(2);
  engine.setLayerGap(v);
});

$("rng-local-relief").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-local-relief").textContent = `${Math.round(v * 100)}%`;
  engine.setLocalRelief(v);
});

// ---- Lean Composable Algorithm Toggles (Ours + CLPD + Teammate) ----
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

function readEnabledModifiers() {
  return Array.from(document.querySelectorAll(".chk-mod"))
    .filter((el) => el.checked)
    .map((el) => el.dataset.mod);
}

function applyPresetToControls(presetKey, autoRun = false) {
  const p = COMPOSE_PRESETS[presetKey];
  if (!p) return;
  const modSet = new Set(p.modifiers);
  document.querySelectorAll(".chk-mod").forEach((el) => {
    el.checked = modSet.has(el.dataset.mod);
  });
  if (autoRun) runComposableDepth(false, presetKey);
}

function syncComposableUIFromManifest(manifest) {
  const k = manifest?.numLayers || 5;
  const isV8 = (manifest?.version || 1) >= 8;
  const kBadge = $("layer-k-badge");
  if (kBadge) kBadge.textContent = isV8 ? `LDI ${k} 层` : `v${manifest?.version || 7} · ${k} 层`;

  // Auto-select optimal render paradigm when switching between v8 (True-Depth LDI) and historical v6/v7 snapshots
  setRenderStyleUI(isV8 ? 3 : 2);

  const ac = manifest?.activeComposition;
  if (!ac) {
    applyPresetToControls("optimal_fusion", false);
    return;
  }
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
  const modifiers = readEnabledModifiers();

  badge.textContent = rebuildLayers ? "分层烘焙中..." : "重算中...";
  badge.classList.add("busy");
  btnApply.disabled = true;
  btnBake.disabled = true;
  statusEl.textContent = rebuildLayers
    ? `正在用 ${modifiers.length} 个函数重新自适应分层 + SD1.5窄带生成 + 逐层估深...`
    : `正在实时重算（${modifiers.join(" → ") || "原始 DAV2"}）...`;

  try {
    const res = await fetch(`/api/scenes/${currentManifest.id}/compose-depth`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset: presetKey,
        weights: { m1_vit: 1.0 },
        modifiers,
        scribbles: [],
        rebuildLayers,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    await engine.reloadBakedDepthTextures(rebuildLayers);
    setDepthSourceUI(0);
    badge.textContent = `${modifiers.length} 函数 · ${Math.round(data.elapsedMs)}ms`;
    statusEl.textContent = rebuildLayers
      ? `✅ 自适应分层与逐层深度已重新烘焙 (${(data.elapsedMs / 1000).toFixed(1)}s)！`
      : `✅ 实时重算完成 (${Math.round(data.elapsedMs)}ms)！开启下方卷帘可直观对比`;
  } catch (err) {
    badge.textContent = "失败";
    statusEl.textContent = `重算失败: ${err.message}`;
  } finally {
    badge.classList.remove("busy");
    btnApply.disabled = false;
    btnBake.disabled = false;
  }
}

$("sel-compose-preset").addEventListener("change", (e) => applyPresetToControls(e.target.value, true));
$("btn-compose-apply").addEventListener("click", () => runComposableDepth(false, "custom"));
$("btn-compose-bake").addEventListener("click", () => runComposableDepth(true, "custom"));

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
  $("val-explode").textContent = `${Math.round((v / 0.55) * 100)}%`;
  engine.setExplode(v);
});

$("chk-sr").addEventListener("change", (e) => engine.setEnableSrBoost(e.target.checked));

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

// Subtle Atmosphere
$("chk-mist").addEventListener("change", (e) => (engine.state.enableMist = e.target.checked));
$("chk-water").addEventListener("change", (e) => (engine.state.enableWater = e.target.checked));
$("chk-aerial").addEventListener("change", (e) => (engine.state.enableAerial = e.target.checked));
$("chk-hover").addEventListener("change", (e) => (engine.state.hoverParallax = e.target.checked));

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

// ---- Teammate Showcase Modal (`tpuyoung123/guhua-stereo-viewer`) ----
let tmScenes = [];
let tmCurrent = null;
let tmActiveView = "sideview";
let tmMouseNorm = { x: 0, y: 0 };
let tmAutoAnim = true;
let tmRafId = null;

function openImageLightbox(url) {
  if (url) window.open(url, "_blank", "noopener");
}

function updateTmParallaxTransform(nx, ny) {
  const stack = $("tm-parallax-stack");
  const farEl = $("tm-layer-far");
  const midEl = $("tm-layer-mid");
  const nearEl = $("tm-layer-near");
  if (!stack || !farEl || !midEl || !nearEl) return;

  const shiftPx = parseFloat($("tm-rng-shift").value || "30");
  const explode = parseFloat($("tm-rng-explode").value || "0.22");
  const zStep = explode * 110;
  const rotY = nx * (10 + explode * 18);
  const rotX = -ny * (5 + explode * 6);

  stack.style.transform = `rotateY(${rotY.toFixed(2)}deg) rotateX(${rotX.toFixed(2)}deg)`;
  farEl.style.transform = `translate3d(${(-nx * shiftPx * 0.15).toFixed(1)}px, ${(-ny * shiftPx * 0.08).toFixed(1)}px, ${(-zStep).toFixed(1)}px)`;
  midEl.style.transform = `translate3d(${(nx * shiftPx * 0.45).toFixed(1)}px, ${(ny * shiftPx * 0.22).toFixed(1)}px, 0px)`;
  nearEl.style.transform = `translate3d(${(nx * shiftPx * 1.0).toFixed(1)}px, ${(ny * shiftPx * 0.48).toFixed(1)}px, ${(zStep).toFixed(1)}px)`;
}

function startTmParallaxLoop() {
  if (tmRafId) cancelAnimationFrame(tmRafId);
  const tick = (t) => {
    const modal = $("teammate-modal");
    if (modal.classList.contains("hidden") || tmActiveView !== "parallax") {
      tmRafId = null;
      return;
    }
    if (tmAutoAnim) {
      const nx = Math.sin(t * 0.0014);
      const ny = Math.sin(t * 0.0009) * 0.35;
      updateTmParallaxTransform(nx, ny);
    } else {
      updateTmParallaxTransform(tmMouseNorm.x, tmMouseNorm.y);
    }
    tmRafId = requestAnimationFrame(tick);
  };
  tmRafId = requestAnimationFrame(tick);
}

function setTmView(viewName) {
  tmActiveView = viewName;
  document.querySelectorAll("#tm-view-tabs .chip").forEach((b) => {
    b.classList.toggle("active", b.dataset.tmview === viewName);
  });
  ["sideview", "parallax", "stage", "pipeline"].forEach((k) => {
    const el = $(`tm-pane-${k}`);
    if (el) el.classList.toggle("hidden", k !== viewName);
  });
  if (viewName === "parallax") {
    startTmParallaxLoop();
  } else if (tmRafId) {
    cancelAnimationFrame(tmRafId);
    tmRafId = null;
  }
}

function renderTeammateScene(item) {
  tmCurrent = item;
  const base = item.baseUrl;
  const f = item.files || {};
  const url = (rel) => (rel ? `${base}/${rel}?t=${Date.now()}` : "");

  // Highlight active scene pill
  document.querySelectorAll("#tm-scene-tabs .chip").forEach((b) => {
    b.classList.toggle("active", b.dataset.tmid === item.id);
  });

  // Linked main-stage compare button
  const cmpBtn = $("btn-tm-compare-ours");
  if (item.linkedSceneId && scenesList.some((s) => s.id === item.linkedSceneId)) {
    cmpBtn.classList.remove("hidden");
    cmpBtn.dataset.linked = item.linkedSceneId;
  } else {
    cmpBtn.classList.add("hidden");
  }

  // 1. Sideview poster
  const imgSide = $("tm-img-sideview");
  imgSide.src = url(f.sideview);
  imgSide.onclick = () => openImageLightbox(`${base}/${f.sideview}`);

  // 2. Interactive 3-layer cutout parallax stage
  const stack = $("tm-parallax-stack");
  if (item.width && item.height) {
    stack.style.aspectRatio = `${item.width} / ${item.height}`;
  }
  $("tm-layer-far").src = url(f.layerFar);
  $("tm-layer-mid").src = url(f.layerMid);
  $("tm-layer-near").src = url(f.layerNear);

  // 3. Stage exhibition & look_left / aligned / look_right
  const imgStage = $("tm-img-stage");
  imgStage.src = url(f.stage);
  imgStage.onclick = () => openImageLightbox(`${base}/${f.stage}`);
  $("tm-img-look-left").src = url(f.lookLeft);
  $("tm-img-look-left").onclick = () => openImageLightbox(`${base}/${f.lookLeft}`);
  $("tm-img-aligned").src = url(f.aligned);
  $("tm-img-aligned").onclick = () => openImageLightbox(`${base}/${f.aligned}`);
  $("tm-img-look-right").src = url(f.lookRight);
  $("tm-img-look-right").onclick = () => openImageLightbox(`${base}/${f.lookRight}`);

  // 4. Pipeline breakdown gallery
  const grid = $("tm-pipeline-grid");
  const cards = [
    { title: "原始古画 (original.jpg)", rel: f.original, tag: "输入" },
    { title: "DAV2-L 原始深度 (depth_model16)", rel: f.depthModelVis, tag: "模型基线" },
    { title: "优化+触地定序深度 (depth16)", rel: f.depthVis, tag: "Ink+Void+定序" },
    { title: "定序深度伪彩 (Inferno)", rel: f.depthInferno, tag: "伪彩" },
    { title: "OpenGL 法线贴图 (normal.png)", rel: f.normal, tag: "法线" },
    { title: "SLIC 区域与触地线 (contacts.jpg)", rel: f.contacts, tag: `${item.regionsCount}区域` },
  ];
  if (f.objectsOverlay) {
    cards.push({ title: "SlimSAM 对象掩码叠加", rel: f.objectsOverlay, tag: `SlimSAM (${item.objectsCount}对象)` });
  }
  if (f.objectsVis) {
    cards.push({ title: "SlimSAM 独立分割实例图", rel: f.objectsVis, tag: "类别无关" });
  }
  grid.innerHTML = "";
  cards.forEach((c) => {
    if (!c.rel) return;
    const fig = document.createElement("figure");
    fig.className = "tm-pipe-card";
    const fullUrl = `${base}/${c.rel}`;
    fig.innerHTML = `<img src="${url(c.rel)}" alt="${c.title}" /><figcaption><span>${c.title}</span><span class="src-tag tag-tm">${c.tag}</span></figcaption>`;
    fig.querySelector("img").onclick = () => openImageLightbox(fullUrl);
    grid.appendChild(fig);
  });

  // Footer telemetry
  const g = item.groups || {};
  const movesStr = item.objectMoves && item.objectMoves.length
    ? ` · SlimSAM 约束移动 ${item.objectMoves.length} 块`
    : item.useSlimSAM
      ? ` · SlimSAM 识别 ${item.objectsCount} 对象`
      : "";
  $("tm-footer").innerHTML =
    `<span><strong>${item.title}</strong> (${item.width}×${item.height}) · SLIC ${item.regionsCount} 区 → 近[${(g.near || []).join(",")}] / 中[${(g.mid || []).join(",")}] / 远[${(g.far || []).join(",")}] · 远层 Telea 补洞 ${(item.inpaintedFraction * 100).toFixed(1)}%${movesStr}</span>` +
    `<span>RTX 4060 实测耗时 ${item.elapsedSec}s</span>`;
}

async function openTeammateModal(preferId = null) {
  $("teammate-modal").classList.remove("hidden");
  $("tm-footer").textContent = "正在加载队友部署场景...";
  try {
    const res = await fetch("/api/teammate/scenes");
    const data = await res.json();
    tmScenes = data.scenes || [];
    const tabs = $("tm-scene-tabs");
    tabs.innerHTML = "";
    if (!tmScenes.length) {
      $("tm-footer").textContent = "尚未烘焙队友场景，请点击右上角「对当前主画作运行」或运行 scripts/bake_teammate_showcase.py";
      return;
    }
    tmScenes.forEach((sc) => {
      const btn = document.createElement("button");
      btn.className = "chip";
      btn.dataset.tmid = sc.id;
      btn.textContent = sc.useSlimSAM ? `${sc.title} · SlimSAM` : sc.title;
      btn.addEventListener("click", () => renderTeammateScene(sc));
      tabs.appendChild(btn);
    });
    const pick =
      (preferId && tmScenes.find((s) => s.id === preferId)) ||
      (currentManifest && tmScenes.find((s) => s.linkedSceneId === currentManifest.id)) ||
      tmScenes[0];
    renderTeammateScene(pick);
    setTmView(tmActiveView);
  } catch (err) {
    $("tm-footer").textContent = `加载队友部署失败: ${err.message}`;
  }
}

$("btn-teammate").addEventListener("click", () => openTeammateModal());
$("btn-close-teammate").addEventListener("click", () => {
  $("teammate-modal").classList.add("hidden");
  if (tmRafId) {
    cancelAnimationFrame(tmRafId);
    tmRafId = null;
  }
});

document.querySelectorAll("#tm-view-tabs .chip").forEach((btn) => {
  btn.addEventListener("click", () => setTmView(btn.dataset.tmview));
});

$("tm-rng-shift").addEventListener("input", (e) => {
  $("tm-val-shift").textContent = `${e.target.value}px`;
  if (!tmAutoAnim) updateTmParallaxTransform(tmMouseNorm.x, tmMouseNorm.y);
});
$("tm-rng-explode").addEventListener("input", (e) => {
  $("tm-val-explode").textContent = `${Math.round(parseFloat(e.target.value) * 100)}%`;
  if (!tmAutoAnim) updateTmParallaxTransform(tmMouseNorm.x, tmMouseNorm.y);
});
$("tm-chk-auto").addEventListener("change", (e) => {
  tmAutoAnim = e.target.checked;
});
$("tm-btn-look-left").addEventListener("click", () => {
  tmAutoAnim = false;
  $("tm-chk-auto").checked = false;
  tmMouseNorm = { x: -1.0, y: 0 };
  updateTmParallaxTransform(-1.0, 0);
});
$("tm-btn-look-right").addEventListener("click", () => {
  tmAutoAnim = false;
  $("tm-chk-auto").checked = false;
  tmMouseNorm = { x: 1.0, y: 0 };
  updateTmParallaxTransform(1.0, 0);
});

const tmStage = $("tm-parallax-stage");
tmStage.addEventListener("pointermove", (e) => {
  const rect = tmStage.getBoundingClientRect();
  tmMouseNorm.x = Math.max(-1, Math.min(1, ((e.clientX - rect.left) / rect.width - 0.5) * 2));
  tmMouseNorm.y = Math.max(-1, Math.min(1, ((e.clientY - rect.top) / rect.height - 0.5) * 2));
  if (tmAutoAnim) {
    tmAutoAnim = false;
    $("tm-chk-auto").checked = false;
  }
  updateTmParallaxTransform(tmMouseNorm.x, tmMouseNorm.y);
});

$("btn-tm-compare-ours").addEventListener("click", async () => {
  const linked = $("btn-tm-compare-ours").dataset.linked;
  $("teammate-modal").classList.add("hidden");
  if (linked && (!currentManifest || currentManifest.id !== linked)) {
    $("scene-select").value = linked;
    await loadScene(linked);
  }
});

$("btn-tm-run-current").addEventListener("click", async () => {
  if (!currentManifest) return;
  const btn = $("btn-tm-run-current");
  btn.disabled = true;
  const oldText = btn.textContent;
  btn.textContent = "⏳ 4060 运行队友管线中...";
  $("tm-footer").textContent = `正在对「${currentManifest.title}」执行队友 DAV2-L + InkPrior + 触地定序 + 立牌侧视渲染...`;
  try {
    const res = await fetch(`/api/teammate/run-current/${encodeURIComponent(currentManifest.id)}`, {
      method: "POST",
    });
    if (!res.ok) throw new Error(await res.text());
    const manifest = await res.json();
    await openTeammateModal(manifest.id);
  } catch (err) {
    $("tm-footer").textContent = `实时运行队友管线失败: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = oldText;
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("teammate-modal").classList.contains("hidden")) {
    $("teammate-modal").classList.add("hidden");
  }
});

// Expose engine cleanly for automated visual inspection & debugging
window.__guofengEngine = engine;
window.__openTeammateModal = openTeammateModal;
window.__setTmView = setTmView;

// ---- Bootstrap ----
fetchHealth();
loadVersionsList();
loadScenesList();
