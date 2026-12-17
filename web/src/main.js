import "./style.css";
import { GuofengSceneEngine } from "./sceneEngine.js";

const $ = (id) => document.getElementById(id);

const canvas = $("gl-canvas");
const loupeCanvas = $("loupe-canvas");
const splitOverlay = $("split-overlay");
const splitLine = $("split-line");
const splitLabelLeft = $("split-label-left");
const splitLabelRight = $("split-label-right");

let scenesList = [];
let currentManifest = null;
let loupeNorm = { x: 0.5, y: 0.5 };
let loupeVisibleState = false;

const engine = new GuofengSceneEngine(canvas, (info) => {
  $("t-fps").textContent = info.fps;
  $("t-angle").textContent = `${info.yawDeg}° / ${info.pitchDeg}°`;
  $("val-zoom").textContent = `${info.zoom.toFixed(2)}×`;
  $("val-lod").textContent = `${info.zoomBoostPct}%`;
  $("lod-bar").style.width = `${info.zoomBoostPct}%`;

  // Sync split-screen line during automated cinematics
  if (info.splitEnabled) {
    splitOverlay.classList.remove("hidden");
    splitLine.style.left = `${info.splitX * 100}%`;
    updateSplitLabels();
  } else {
    splitOverlay.classList.add("hidden");
  }

  // Sync circular loupe visibility & drawing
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

// ---- Helper Labels ----
const MODE_NAMES = ["3D 立体", "原画平面", "水墨深度图", "伪彩深度图", "补全高亮"];
const GROUP_NAMES = {
  ours: "完整方案 (LaMa+超分)",
  traditional: "对照B · 传统修补",
  baseline: "对照A · 单层无补全",
};

function updateSplitLabels() {
  const l = engine.state.leftConfig;
  const r = engine.state.rightConfig;
  splitLabelLeft.textContent = l.viewMode === 0 ? GROUP_NAMES[l.group] : MODE_NAMES[l.viewMode];
  splitLabelRight.textContent = r.viewMode === 0 ? GROUP_NAMES[r.group] : MODE_NAMES[r.viewMode];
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
    }, 320);
    setTimeout(() => {
      curtain.classList.add("hidden");
    }, 1850);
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
  $("loading-text").textContent = `正在载入「${manifest.title}」多层立体曲面...`;
  currentManifest = manifest;

  try {
    await engine.loadScene(manifest);
    $("scene-title").textContent = manifest.title;
    $("scene-subtitle").textContent = manifest.subtitle;
    const m = manifest.metrics || {};
    const t = m.timings || {};
    const mods = manifest.models || {};
    $("t-metrics").textContent =
      `深度: ${(mods.depth || "").split("/").pop()} | 补全: ${mods.inpaint || "-"} | 超分: ${mods.superres || "-"} | 预处理: ${t.total_s ?? "-"}s | 峰值显存: ${m.peakVramMB ?? "-"}MB`;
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

// Panel collapse
$("btn-toggle-panel").addEventListener("click", () => {
  const panel = $("control-panel");
  panel.classList.toggle("collapsed");
  $("btn-toggle-panel").textContent = panel.classList.contains("collapsed") ? "◂" : "▸";
});

// View Mode buttons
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

// Control Group buttons
$("group-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-group]");
  if (!btn) return;
  document.querySelectorAll("#group-btns button").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  engine.setControlGroup(btn.dataset.group);
});

// Split-Screen comparison
function parsePresetVal(val) {
  const [group, viewStr] = val.split(":");
  return { group, viewMode: parseInt(viewStr, 10) };
}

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

// Drag split-screen handle
let draggingSplit = false;
splitLine.addEventListener("pointerdown", (e) => {
  e.stopPropagation();
  draggingSplit = true;
  splitLine.setPointerCapture(e.pointerId);
});
splitLine.addEventListener("pointermove", (e) => {
  if (!draggingSplit) return;
  const ratio = e.clientX / window.innerWidth;
  engine.setSplitX(ratio);
  splitLine.style.left = `${engine.state.splitX * 100}%`;
});
splitLine.addEventListener("pointerup", () => (draggingSplit = false));

// Depth / Explode / Inpaint Growth sliders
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

$("btn-demo-growth").addEventListener("click", () => {
  engine.playCinematic("explode_growth");
});

// Zoom Dynamic Detail Enhancement & Loupe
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
  fd.append("title", $("inp-title").value || "自定义山水局部");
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

// ---- Bootstrap ----
fetchHealth();
loadScenesList();
