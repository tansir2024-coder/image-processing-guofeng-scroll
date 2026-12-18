import * as THREE from "three";
import {
  DOF_FRAGMENT_SHADER,
  DOF_VERTEX_SHADER,
  LAYER_FRAGMENT_SHADER,
  LAYER_VERTEX_SHADER,
  MIST_FRAGMENT_SHADER,
  MIST_VERTEX_SHADER,
} from "./shaders.js";
import { CINEMATIC_PRESETS } from "./cinematics.js";

/**
 * Partitioned Ultra-HD Scroll 3D Engine (v2):
 *  - Viewport-driven Zone Streaming (loads only visible zones + prefetches 1 neighbor,
 *    dynamically streams Ultra-HD detail textures on focus/zoom, evicts far off-screen zones)
 *  - Artifact-free layer-by-layer depth-cleared rendering (zero Z-fighting, zero dark fringe halos)
 *  - First-class smooth long-scroll panning (Left-drag Pan mode + WASD/Arrows + Minimap scrub)
 *    plus large-angle orbit rotation (+/- 24 deg)
 */
export class GuofengSceneEngine {
  constructor(canvas, onStateChange = null) {
    this.canvas = canvas;
    this.onStateChange = onStateChange;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x111315, 1);
    this.renderer.autoClear = false;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.1, 35);
    this.camera.position.set(0, 0, 3.0);

    // Offscreen render target + DepthTexture for optional Bokeh DOF
    this.rt = null;
    this.dofScene = new THREE.Scene();
    this.dofCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.dofMat = new THREE.ShaderMaterial({
      vertexShader: DOF_VERTEX_SHADER,
      fragmentShader: DOF_FRAGMENT_SHADER,
      uniforms: {
        uColorTex: { value: null },
        uDepthTex: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / 1280, 1 / 720) },
        uFocusDepth: { value: 0.45 },
        uAperture: { value: 0.0 },
        uCameraNear: { value: 0.1 },
        uCameraFar: { value: 35.0 },
      },
      depthTest: false,
      depthWrite: false,
    });
    this.dofScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.dofMat));

    // Separate render buckets for strictly ordered, artifact-free layer-by-layer rendering
    this.overviewScene = new THREE.Scene();
    this.baselineScene = new THREE.Scene();
    this.layerScenes = []; // array of THREE.Scene, one per depth layer 0..N-1
    this.mistScenes = [];  // inter-layer mist scenes
    this.birdsScene = new THREE.Scene();
    this.petalsScene = new THREE.Scene();

    this.manifest = null;
    this.baseUrl = "";
    this.paperGrainTex = null;
    this.overviewMesh = null;
    this.overviewImgEl = null;

    // Partitioned zone records: { def, state, uhdLoaded, uhdBlend, meshes, baselineMesh, textures, uhdImgEl, ... }
    this.zones = [];
    this.planeW = 3.2;
    this.planeH = 2.0;
    this.numLayers = 4;

    this.birds = [];
    this.petals = null;

    // Interactive state
    this.state = {
      interactionMode: "pan", // "pan" | "orbit" | "scribble"
      viewMode: 0, // 0=3D, 1=Original, 2=InkDepth, 3=ColorDepth, 4=SynthHighlight, 5=CLPD_Semantic
      controlGroup: "ours", // "ours" | "traditional" | "baseline"
      depthSource: 0, // 0=v5PerLayerStitched, 1=DAV2Raw, 2=GlobalCoarse
      renderStyle: 2, // 0=Continuous, 1=AppleCutout, 2=Hybrid25D (Recommended!)
      layerGap: 0.18,
      localRelief: 0.52,
      useComposed3D: false,
      fusionWeights: { w1: 1.0, w2: 0.0, w3: 0.0, w4: 0.0 },
      splitEnabled: false,
      splitX: 0.5,
      leftConfig: { group: "ours", viewMode: 0, depthSource: 0, renderStyle: 1 },
      rightConfig: { group: "ours", viewMode: 0, depthSource: 0, renderStyle: 2 },

      depthScale: 0.46,
      reliefProgress: 1.0,
      targetRelief: 1.0,
      explode: 0.0,
      targetExplode: 0.0,
      inpaintReveal: 1.0,

      enableSrBoost: true,
      enableMist: true,
      enableLife: true,
      enableWater: true,
      enableAerial: true,
      enableDof: false,
      focusDepth: 0.48,
      dofAperture: 0.50,
      lightingMode: 0,
      hoverParallax: true,

      contourPulse: -0.3,
      contourScanning: false,
      inkWipe: 1.0,
      loupeVisible: false,
    };

    // Camera state
    this.camHome = { yaw: 0, pitch: 0, zoom: 1.08, panX: 0, panY: 0 };
    this.camTarget = { ...this.camHome };
    this.camCurrent = { ...this.camHome };
    this.pointerNorm = { x: 0, y: 0 };
    this.keysDown = new Set();

    // Active cinematic
    this.activeCinematic = null;
    this.cinematicTime = 0;

    // Video recorder
    this.mediaRecorder = null;
    this.recordedChunks = [];
    this.isRecording = false;

    // Timing & telemetry
    this.clock = new THREE.Clock();
    this.elapsed = 0;
    this.fps = 60;
    this._frameCount = 0;
    this._fpsTimer = 0;
    this._streamTimer = 0;

    this._initInputListeners();
    this._handleResize();
    window.addEventListener("resize", () => this._handleResize());
    this._animate();
  }

  _initInputListeners() {
    let dragging = false;
    let dragAction = "pan";
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.canvas.addEventListener("pointerdown", (e) => {
      if (this.activeCinematic) this.stopCinematic();
      dragging = true;
      const isSecondary = e.button === 2 || e.shiftKey || e.altKey;
      if (this.state.interactionMode === "pan") {
        dragAction = isSecondary ? "orbit" : "pan";
      } else {
        dragAction = isSecondary ? "pan" : "orbit";
      }
      lastX = e.clientX;
      lastY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this.pointerNorm.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNorm.y = -(((e.clientY - rect.top) / rect.height) * 2 - 1);

      if (!dragging) return;
      const dx = (e.clientX - lastX) / rect.width;
      const dy = (e.clientY - lastY) / rect.height;
      lastX = e.clientX;
      lastY = e.clientY;

      if (dragAction === "orbit") {
        this.camTarget.yaw = THREE.MathUtils.clamp(this.camTarget.yaw - dx * 1.45, -0.44, 0.44);
        this.camTarget.pitch = THREE.MathUtils.clamp(this.camTarget.pitch + dy * 0.95, -0.28, 0.28);
      } else {
        // World-accurate drag panning scaled to current frustum height & width
        const dist = 3.05 / this.camTarget.zoom;
        const visH = 2 * dist * Math.tan(THREE.MathUtils.degToRad(this.camera.fov * 0.5));
        const visW = visH * this.camera.aspect;
        this.camTarget.panX -= dx * visW;
        this.camTarget.panY += dy * visH;
        this._clampPan();
      }
    });

    const endDrag = (e) => {
      dragging = false;
      try {
        this.canvas.releasePointerCapture(e.pointerId);
      } catch {}
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (this.activeCinematic) this.stopCinematic();
        const factor = Math.exp(-e.deltaY * 0.0012);
        this.camTarget.zoom = THREE.MathUtils.clamp(this.camTarget.zoom * factor, 0.65, 4.2);
        this._clampPan();
      },
      { passive: false }
    );

    this.canvas.addEventListener("dblclick", () => this.resetCamera());

    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      this.keysDown.add(e.key.toLowerCase());
    });
    window.addEventListener("keyup", (e) => {
      this.keysDown.delete(e.key.toLowerCase());
    });
  }

  getPanBounds(zoomVal = this.camTarget.zoom) {
    const dist = 3.05 / Math.max(0.5, zoomVal);
    const visH = 2 * dist * Math.tan(THREE.MathUtils.degToRad(this.camera.fov * 0.5));
    const visW = visH * this.camera.aspect;
    const maxX = Math.max(0.05, (this.planeW - visW * 0.68) * 0.5);
    const maxY = Math.max(0.05, (this.planeH - visH * 0.68) * 0.5);
    return { maxX, maxY, visW, visH };
  }

  _clampPan() {
    const { maxX, maxY } = this.getPanBounds(this.camTarget.zoom);
    this.camTarget.panX = THREE.MathUtils.clamp(this.camTarget.panX, -maxX, maxX);
    this.camTarget.panY = THREE.MathUtils.clamp(this.camTarget.panY, -maxY, maxY);
  }

  /** Jump/scrub smoothly to normalized scroll coordinates (nx: 0..1 left->right, ny: 0..1 top->bottom). */
  panToNormalized(nx, ny) {
    if (this.activeCinematic) this.stopCinematic();
    this.camTarget.panX = (nx - 0.5) * this.planeW;
    this.camTarget.panY = (0.5 - ny) * this.planeH;
    this._clampPan();
  }

  _handleResize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = Math.max(1, parent.clientWidth);
    const h = Math.max(1, parent.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();

    const dpr = this.renderer.getPixelRatio();
    const rtw = Math.floor(w * dpr);
    const rth = Math.floor(h * dpr);
    if (this.rt) this.rt.dispose();
    this.rt = new THREE.WebGLRenderTarget(rtw, rth, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
    });
    this.rt.depthTexture = new THREE.DepthTexture(rtw, rth);
    this.rt.depthTexture.type = THREE.UnsignedIntType;
    this.dofMat.uniforms.uTexelSize.value.set(1 / rtw, 1 / rth);
  }

  _clearSceneBucket(sc) {
    while (sc.children.length > 0) {
      const obj = sc.children.pop();
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    }
  }

  _disposeCurrentScene() {
    this.zones.forEach((z) => this._evictZoneBase(z));
    this.zones = [];
    this._clearSceneBucket(this.overviewScene);
    this._clearSceneBucket(this.baselineScene);
    this.layerScenes.forEach((sc) => this._clearSceneBucket(sc));
    this.mistScenes.forEach((sc) => this._clearSceneBucket(sc));
    this._clearSceneBucket(this.birdsScene);
    this._clearSceneBucket(this.petalsScene);
    this.layerScenes = [];
    this.mistScenes = [];
    if (this.paperGrainTex) {
      this.paperGrainTex.dispose();
      this.paperGrainTex = null;
    }
    this.overviewMesh = null;
    this.overviewImgEl = null;
    this.birds = [];
    this.petals = null;
  }

  _loadTexture(url, isColor = true) {
    return new Promise((resolve, reject) => {
      const loader = new THREE.TextureLoader();
      loader.setCrossOrigin("anonymous");
      loader.load(
        url,
        (tex) => {
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
          tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
          resolve(tex);
        },
        undefined,
        reject
      );
    });
  }

  _loadHtmlImage(url) {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = url;
    });
  }

  async loadScene(manifest) {
    this._disposeCurrentScene();
    this.manifest = manifest;
    this.baseUrl = manifest.baseUrl || `/assets/scenes/${manifest.id}`;
    this._cacheBust = `?v=${Date.now()}`;
    const ovUrl = (f) => `${this.baseUrl}/${f}${this._cacheBust}`;

    this.numLayers = manifest.numLayers || 4;
    for (let i = 0; i < this.numLayers; i++) {
      this.layerScenes.push(new THREE.Scene());
    }

    // World dimensions scaled cleanly by orientation:
    //  - wide-scroll (千里江山图 4.68:1): height = 2.0, width = 9.37 (full panoramic wall!)
    //  - tall-scroll (溪山行旅图 0.50:1): width = 2.0, height = 4.01 (towering hanging scroll!)
    //  - standard: height = 2.0, width = 2.0 * aspect
    if (manifest.layout === "tall-scroll") {
      this.planeW = 2.1;
      this.planeH = this.planeW / (manifest.aspect || 0.5);
    } else {
      this.planeH = 2.0;
      this.planeW = this.planeH * (manifest.aspect || 1.6);
    }

    // Load lightweight global overview + Xuan paper grain immediately
    const [ovTex, ovImg, paperTex] = await Promise.all([
      this._loadTexture(ovUrl(manifest.overview.image), true),
      this._loadHtmlImage(ovUrl(manifest.overview.image)),
      this._loadTexture(ovUrl(manifest.overview.paperGrain), false),
    ]);
    paperTex.wrapS = THREE.RepeatWrapping;
    paperTex.wrapT = THREE.RepeatWrapping;
    this.paperGrainTex = paperTex;
    this.overviewImgEl = ovImg;

    // Fallback overview backdrop placed behind zones so fast scrubbing never flashes empty space
    const ovGeo = new THREE.PlaneGeometry(this.planeW, this.planeH);
    const ovMat = new THREE.MeshBasicMaterial({ map: ovTex, depthWrite: false, depthTest: false });
    this.overviewMesh = new THREE.Mesh(ovGeo, ovMat);
    this.overviewMesh.position.z = -0.35;
    this.overviewScene.add(this.overviewMesh);

    // Prepare zone metadata records (zones stream textures lazily based on camera frustum!)
    this.zones = manifest.zones.map((zdef) => {
      const worldX0 = (zdef.u0 - 0.5) * this.planeW;
      const worldX1 = (zdef.u1 - 0.5) * this.planeW;
      // Image v0=top(0)..v1=bottom(1) -> World Y=+planeH/2 .. -planeH/2
      const worldYTop = (0.5 - zdef.v0) * this.planeH;
      const worldYBot = (0.5 - zdef.v1) * this.planeH;
      return {
        def: zdef,
        worldX0,
        worldX1,
        worldYBot,
        worldYTop,
        centerX: 0.5 * (worldX0 + worldX1),
        centerY: 0.5 * (worldYBot + worldYTop),
        width: worldX1 - worldX0,
        height: worldYTop - worldYBot,
        status: "unloaded", // "unloaded" | "loading-base" | "base" | "loading-uhd" | "uhd"
        uhdBlend: 0.0,
        baseTextures: [],
        uhdTextures: [],
        layerMeshes: [],
        baselineMesh: null,
        baseOrigImg: null,
        uhdImgEl: null,
      };
    });

    // Inter-layer volumetric mist planes spanning the scroll
    const mistColor = manifest.style === "blue-green" ? new THREE.Color(0xe5decb) : new THREE.Color(0xede7da);
    for (let i = 0; i < this.numLayers - 1; i++) {
      const sc = new THREE.Scene();
      const mistGeo = new THREE.PlaneGeometry(this.planeW * 1.02, this.planeH * 0.94);
      const mistMat = new THREE.ShaderMaterial({
        vertexShader: MIST_VERTEX_SHADER,
        fragmentShader: MIST_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0.16 - i * 0.03 },
          uSeed: { value: i * 1.37 + 0.4 },
          uColor: { value: mistColor },
        },
        transparent: true,
        depthWrite: false,
        depthTest: false,
      });
      const mistMesh = new THREE.Mesh(mistGeo, mistMat);
      mistMesh.userData = { layerIdx: i + 0.5 };
      sc.add(mistMesh);
      this.mistScenes.push(sc);
    }

    this._buildLivingElements();

    // Smart initial framing: frame a gorgeous full museum window (not zoomed out into a thin strip!)
    if (manifest.layout === "wide-scroll") {
      // Start centered on the majestic central peaks & approaching the Pavilion Bridge
      this.camHome = { yaw: 0.04, pitch: 0.01, zoom: 1.08, panX: this.planeW * 0.10, panY: 0.0 };
    } else if (manifest.layout === "tall-scroll") {
      // Frame the mid-lower heart of the monumental vertical scroll
      this.camHome = { yaw: 0.0, pitch: 0.0, zoom: 1.08, panX: 0.0, panY: -this.planeH * 0.08 };
    } else {
      this.camHome = { yaw: 0.0, pitch: 0.0, zoom: 1.05, panX: 0.0, panY: 0.0 };
    }

    this.camTarget = { ...this.camHome };
    this.camCurrent = { ...this.camHome };
    this._clampPan();

    // Immediately load initial visible zone(s) before hiding loading screen
    await this._updateZoneStreaming(true);

    this.state.reliefProgress = 0.0;
    this.state.targetRelief = 1.0;
    this.triggerInkWipe();
  }

  // ---- Partitioned Zone Streaming Lifecycle ----

  _zoneDistanceToViewport(z) {
    const { visW, visH } = this.getPanBounds(this.camCurrent.zoom);
    const vx0 = this.camCurrent.panX - visW * 0.58;
    const vx1 = this.camCurrent.panX + visW * 0.58;
    const vy0 = this.camCurrent.panY - visH * 0.58;
    const vy1 = this.camCurrent.panY + visH * 0.58;

    const dx = Math.max(0, z.worldX0 - vx1, vx0 - z.worldX1);
    const dy = Math.max(0, z.worldYBot - vy1, vy0 - z.worldYTop);
    const distToCenter = Math.hypot(z.centerX - this.camCurrent.panX, z.centerY - this.camCurrent.panY);
    const visible = dx === 0 && dy === 0;
    return { visible, gap: Math.hypot(dx, dy), distToCenter };
  }

  async _updateZoneStreaming(awaitInitial = false) {
    if (!this.zones.length) return;
    const loadPromises = [];
    const { visW, visH } = this.getPanBounds(this.camCurrent.zoom);
    const prefetchMargin = Math.max(visW, visH) * 0.72;
    const evictMargin = Math.max(visW, visH) * 1.85;

    for (const z of this.zones) {
      const { visible, gap } = this._zoneDistanceToViewport(z);
      const wantBase = visible || gap < prefetchMargin;
      // Stream UHD detail whenever a zone is visible and either zoomed in or actively focused
      const wantUhd = visible && (this.camCurrent.zoom >= 1.18 || this.zones.length <= 2);

      if (wantBase && z.status === "unloaded") {
        const p = this._loadZoneBase(z);
        if (awaitInitial && visible) loadPromises.push(p);
      } else if (wantUhd && z.status === "base") {
        this._loadZoneUhd(z);
      } else if (!visible && gap > evictMargin && (z.status === "base" || z.status === "uhd")) {
        // Evict distant off-screen zone textures to keep GPU memory crisp!
        this._evictZoneBase(z);
      } else if (!visible && z.status === "uhd") {
        // Downgrade non-visible neighbor back to base resolution
        this._evictZoneUhd(z);
      }
    }

    if (awaitInitial && loadPromises.length) {
      await Promise.all(loadPromises);
    }
  }

  async _loadZoneBase(z) {
    if (z.status !== "unloaded") return;
    z.status = "loading-base";
    const zBase = `${this.baseUrl}/zones/${z.def.id}`;
    const u = (f) => `${zBase}/${f}${this._cacheBust}`;
    const myManifest = this.manifest;

    try {
      const m1File = z.def.assets.depthM1 || z.def.assets.depth;
      const globalFile = z.def.assets.depthGlobal || m1File;
      const clpdFile = z.def.assets.clpdSemVis || z.def.assets.original;
      const [
        origTex,
        depthTex,
        depthM1Tex,
        depthGlobalTex,
        clpdSemTex,
        normalTex,
        waterTex,
        synthAllTex,
        origImg,
      ] = await Promise.all([
        this._loadTexture(u(z.def.assets.original), true),
        this._loadTexture(u(z.def.assets.depth), false),
        this._loadTexture(u(m1File), false),
        this._loadTexture(u(globalFile), false),
        this._loadTexture(u(clpdFile), true),
        this._loadTexture(u(z.def.assets.normal), false),
        this._loadTexture(u(z.def.assets.waterMask), false),
        this._loadTexture(u(z.def.assets.inpaintMaskAll), false),
        this._loadHtmlImage(u(z.def.assets.original)),
      ]);

      const layerPack = await Promise.all(
        z.def.layers.map(async (l) => {
          const [oursTex, tradTex, lDepthTex, synthTex] = await Promise.all([
            this._loadTexture(u(l.oursTexture), true),
            this._loadTexture(u(l.tradTexture), true),
            this._loadTexture(u(l.depthTexture), false),
            this._loadTexture(u(l.synthMask), false),
          ]);
          return { l, oursTex, tradTex, lDepthTex, synthTex };
        })
      );

      // Abort if user switched scenes while loading
      if (this.manifest !== myManifest) {
        [
          origTex,
          depthTex,
          depthM1Tex,
          depthGlobalTex,
          clpdSemTex,
          normalTex,
          waterTex,
          synthAllTex,
        ].forEach((t) => t.dispose());
        layerPack.forEach((p) => {
          p.oursTex.dispose();
          p.tradTex.dispose();
          p.lDepthTex.dispose();
          p.synthTex.dispose();
        });
        return;
      }

      z.baseTextures = [
        origTex,
        depthTex,
        depthM1Tex,
        depthGlobalTex,
        clpdSemTex,
        normalTex,
        waterTex,
        synthAllTex,
      ];
      layerPack.forEach((p) => z.baseTextures.push(p.oursTex, p.tradTex, p.lDepthTex, p.synthTex));
      z.baseOrigImg = origImg;

      const segX = 160;
      const segY = Math.max(96, Math.round((segX * z.height) / Math.max(0.2, z.width)));
      const fadeVec = new THREE.Vector4(z.def.fadeLeft, z.def.fadeRight, z.def.fadeTop, z.def.fadeBottom);

      const makeUniforms = (colorTex, lDepthTex, synthTex, layerIdx, layerCenter, isBaseline) => ({
        uColorTex: { value: colorTex },
        uSrTex: { value: origTex },
        uDetailHfTex: { value: this.paperGrainTex },
        uPaperGrainTex: { value: this.paperGrainTex },
        uDepthTex: { value: lDepthTex },
        uComposedDepthTex: { value: depthTex },
        uDepthM1Tex: { value: depthM1Tex },
        uDepthGlobalTex: { value: depthGlobalTex },
        uClpdSemTex: { value: clpdSemTex },
        uDepthSource: { value: 0 },
        uUseComposed3D: { value: 0.0 },
        uRenderStyle: { value: this.state.renderStyle },
        uLayerGap: { value: this.state.layerGap },
        uLocalRelief: { value: this.state.localRelief },
        uLayerCenter: { value: layerCenter },
        uNormalTex: { value: normalTex },
        uWaterMaskTex: { value: waterTex },
        uSynthMaskTex: { value: synthTex },
        uZoneFade: { value: fadeVec },
        uTime: { value: 0 },
        uDepthScale: { value: this.state.depthScale },
        uReliefProgress: { value: this.state.reliefProgress },
        uExplodeOffset: { value: this.state.explode },
        uLayerIndex: { value: layerIdx },
        uTotalLayers: { value: this.numLayers },
        uIsBaseline: { value: isBaseline ? 1.0 : 0.0 },
        uIsBackground: { value: isBaseline || layerIdx === 0 ? 1.0 : 0.0 },
        uViewMode: { value: 0 },
        uEnableSrBoost: { value: 1.0 },
        uUhdLoaded: { value: 0.0 },
        uZoomBoost: { value: 0.0 },
        uInpaintReveal: { value: 1.0 },
        uEnableWater: { value: 1.0 },
        uEnableAerial: { value: 1.0 },
        uLightingMode: { value: 0 },
        uContourPulse: { value: -0.3 },
        uInkWipe: { value: 1.0 },
        uEnableSplit: { value: 0.0 },
        uSplitX: { value: 0.5 },
        uClipSide: { value: 0.0 },
      });

      // Control Group A: Baseline Single Mesh for this zone
      const bGeo = new THREE.PlaneGeometry(z.width, z.height, segX, segY);
      const bMat = new THREE.ShaderMaterial({
        vertexShader: LAYER_VERTEX_SHADER,
        fragmentShader: LAYER_FRAGMENT_SHADER,
        uniforms: makeUniforms(origTex, depthTex, synthAllTex, 0, 0.5, true),
        transparent: true, // Needed for seamless zone-edge feathering
        depthTest: true,
        depthWrite: true,
        side: THREE.DoubleSide,
      });
      const bMesh = new THREE.Mesh(bGeo, bMat);
      bMesh.position.set(z.centerX, z.centerY, 0);
      this.baselineScene.add(bMesh);
      z.baselineMesh = bMesh;

      // Layered curved surfaces (Ours & Traditional) placed into dedicated layer buckets
      z.layerMeshes = layerPack.map((p, idx) => {
        const geo = new THREE.PlaneGeometry(z.width, z.height, segX, segY);
        const mat = new THREE.ShaderMaterial({
          vertexShader: LAYER_VERTEX_SHADER,
          fragmentShader: LAYER_FRAGMENT_SHADER,
          uniforms: makeUniforms(p.oursTex, p.lDepthTex, p.synthTex, idx, p.l.depthMean ?? (idx / Math.max(this.numLayers - 1, 1)), false),
          transparent: true,
          // Crucial: within a single layer bucket, depthTest+depthWrite ensures valid 3D self-occlusion,
          // while clearing depth buffer between layer buckets eliminates ALL cross-layer halo fringes!
          depthTest: true,
          depthWrite: idx === 0,
          side: THREE.DoubleSide,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(z.centerX, z.centerY, 0);
        mesh.userData = { oursTex: p.oursTex, tradTex: p.tradTex, index: idx };
        this.layerScenes[idx].add(mesh);
        return mesh;
      });

      z.status = "base";
    } catch (err) {
      console.warn(`Zone ${z.def.id} base load failed:`, err);
      z.status = "unloaded";
    }
  }

  async _loadZoneUhd(z) {
    if (z.status !== "base") return;
    z.status = "loading-uhd";
    const zBase = `${this.baseUrl}/zones/${z.def.id}`;
    const u = (f) => `${zBase}/${f}${this._cacheBust}`;
    const myManifest = this.manifest;

    try {
      const [uhdTex, hfTex, uhdImg] = await Promise.all([
        this._loadTexture(u(z.def.assets.originalSr), true),
        this._loadTexture(u(z.def.assets.detailHf), false),
        this._loadHtmlImage(u(z.def.assets.originalSr)),
      ]);

      if (this.manifest !== myManifest || z.status === "unloaded") {
        uhdTex.dispose();
        hfTex.dispose();
        return;
      }

      z.uhdTextures = [uhdTex, hfTex];
      z.uhdImgEl = uhdImg;
      z.uhdBlend = 0.0;

      const allMeshes = z.baselineMesh ? [z.baselineMesh, ...z.layerMeshes] : z.layerMeshes;
      allMeshes.forEach((m) => {
        m.material.uniforms.uSrTex.value = uhdTex;
        m.material.uniforms.uDetailHfTex.value = hfTex;
      });
      z.status = "uhd";
    } catch (err) {
      console.warn(`Zone ${z.def.id} UHD load failed:`, err);
      z.status = "base";
    }
  }

  _evictZoneUhd(z) {
    if (z.uhdTextures.length) {
      const origTex = z.baseTextures[0];
      const allMeshes = z.baselineMesh ? [z.baselineMesh, ...z.layerMeshes] : z.layerMeshes;
      allMeshes.forEach((m) => {
        if (origTex) m.material.uniforms.uSrTex.value = origTex;
        m.material.uniforms.uUhdLoaded.value = 0.0;
      });
      z.uhdTextures.forEach((t) => t.dispose());
      z.uhdTextures = [];
      z.uhdImgEl = null;
      z.uhdBlend = 0.0;
      if (z.status === "uhd") z.status = "base";
    }
  }

  _evictZoneBase(z) {
    this._evictZoneUhd(z);
    if (z.baselineMesh) {
      this.baselineScene.remove(z.baselineMesh);
      z.baselineMesh.geometry.dispose();
      z.baselineMesh.material.dispose();
      z.baselineMesh = null;
    }
    z.layerMeshes.forEach((m, idx) => {
      if (this.layerScenes[idx]) this.layerScenes[idx].remove(m);
      m.geometry.dispose();
      m.material.dispose();
    });
    z.layerMeshes = [];
    z.baseTextures.forEach((t) => t.dispose());
    z.baseTextures = [];
    z.baseOrigImg = null;
    z.status = "unloaded";
  }

  _buildLivingElements() {
    const birdMat = new THREE.MeshBasicMaterial({
      color: 0x26292b,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
    });
    const birdCount = Math.max(6, Math.round(this.planeW * 2.5));
    for (let i = 0; i < birdCount; i++) {
      const bird = new THREE.Group();
      const wingGeo = new THREE.BufferGeometry();
      wingGeo.setAttribute(
        "position",
        new THREE.Float32BufferAttribute([0, 0, 0, 0.028, 0.008, 0, 0.014, -0.003, 0], 3)
      );
      const leftWing = new THREE.Mesh(wingGeo, birdMat);
      const rightWing = new THREE.Mesh(wingGeo, birdMat);
      rightWing.scale.x = -1;
      bird.add(leftWing, rightWing);
      bird.scale.setScalar(0.5 + Math.random() * 0.5);
      bird.userData = {
        leftWing,
        rightWing,
        speed: 0.08 + Math.random() * 0.06,
        phase: Math.random() * Math.PI * 2,
        baseY: (0.12 + Math.random() * 0.34) * this.planeH,
      };
      bird.position.set((Math.random() - 0.5) * this.planeW, bird.userData.baseY, 0.0);
      this.birdsScene.add(bird);
      this.birds.push(bird);
    }

    const count = Math.max(36, Math.round(this.planeW * 16));
    const positions = new Float32Array(count * 3);
    const velocities = [];
    for (let i = 0; i < count; i++) {
      positions[i * 3] = (Math.random() - 0.5) * this.planeW;
      positions[i * 3 + 1] = (Math.random() - 0.5) * this.planeH;
      positions[i * 3 + 2] = 0.24 + Math.random() * 0.16;
      velocities.push({
        vx: 0.03 + Math.random() * 0.04,
        vy: -0.03 - Math.random() * 0.03,
        phase: Math.random() * Math.PI * 2,
      });
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const pMat = new THREE.PointsMaterial({
      color: 0x3b483d,
      size: 0.015,
      transparent: true,
      opacity: 0.48,
      depthTest: false,
      depthWrite: false,
    });
    this.petals = new THREE.Points(pGeo, pMat);
    this.petals.userData = { velocities };
    this.petalsScene.add(this.petals);
  }

  // ---- Public State Setters ----

  setInteractionMode(mode) {
    this.state.interactionMode = mode === "orbit" ? "orbit" : "pan";
  }

  setViewMode(mode) {
    if (this.state.viewMode !== mode) {
      this.state.viewMode = mode;
      this.state.targetRelief = mode === 1 ? 0.0 : 1.0;
      this.triggerInkWipe();
    }
  }

  setControlGroup(group) {
    this.state.controlGroup = group;
  }

  setDepthSource(src) {
    this.state.depthSource = src;
  }

  setFusionWeights(w1, w2, w3, w4 = 0.0) {
    this.state.fusionWeights = { w1, w2, w3, w4 };
  }

  /** Map a normalized screen point (0..1, 0..1) into global scroll normalized UV (0..1, 0..1) for scribble brush. */
  screenToScrollUv(sx, sy) {
    const { visW, visH } = this.getPanBounds(this.camCurrent.zoom);
    const wx = this.camCurrent.panX + (sx - 0.5) * visW;
    const wy = this.camCurrent.panY + (0.5 - sy) * visH;
    return {
      x: THREE.MathUtils.clamp(wx / this.planeW + 0.5, 0.0, 1.0),
      y: THREE.MathUtils.clamp(0.5 - wy / this.planeH, 0.0, 1.0),
    };
  }

  /**
   * Hot-reload updated composed depth & normal textures across all loaded zones right after
   * stackable modifier composition or scribble propagation (< 1s).
   * If `reloadLayers` is true, also reloads all 5 newly baked LaMa RGBA/depth/synth textures!
   */
  async reloadBakedDepthTextures(reloadLayers = false) {
    this._cacheBust = `?v=${Date.now()}`;
    this.state.useComposed3D = !reloadLayers;
    const promises = [];
    for (const z of this.zones) {
      if (z.status === "unloaded" || z.status === "loading-base") continue;
      const zBase = `${this.baseUrl}/zones/${z.def.id}`;
      const u = (f) => `${zBase}/${f}${this._cacheBust}`;
      const baseJobs = [
        this._loadTexture(u(z.def.assets.depth), false),
        this._loadTexture(u(z.def.assets.normal), false),
      ];
      if (z.def.assets.clpdSemVis) {
        baseJobs.push(this._loadTexture(u(z.def.assets.clpdSemVis), true).catch(() => null));
      }

      promises.push(
        Promise.all(baseJobs).then(async ([newDepth, newNorm, newClpd]) => {
          if (z.baselineMesh) {
            z.baselineMesh.material.uniforms.uDepthTex.value = newDepth;
            z.baselineMesh.material.uniforms.uComposedDepthTex.value = newDepth;
            z.baselineMesh.material.uniforms.uNormalTex.value = newNorm;
            if (newClpd) z.baselineMesh.material.uniforms.uClpdSemTex.value = newClpd;
          }
          z.layerMeshes.forEach((m) => {
            m.material.uniforms.uComposedDepthTex.value = newDepth;
            m.material.uniforms.uNormalTex.value = newNorm;
            if (newClpd) m.material.uniforms.uClpdSemTex.value = newClpd;
          });
          z.baseTextures.push(newDepth, newNorm);
          if (newClpd) z.baseTextures.push(newClpd);

          if (reloadLayers && z.layerMeshes.length === z.def.layers.length) {
            const layerReload = await Promise.all(
              z.def.layers.map(async (l) => {
                const [oursTex, lDepthTex, synthTex] = await Promise.all([
                  this._loadTexture(u(l.oursTexture), true),
                  this._loadTexture(u(l.depthTexture), false),
                  this._loadTexture(u(l.synthMask), false),
                ]);
                return { oursTex, lDepthTex, synthTex };
              })
            );
            layerReload.forEach((lr, idx) => {
              const m = z.layerMeshes[idx];
              if (!m) return;
              m.userData.oursTex = lr.oursTex;
              m.material.uniforms.uColorTex.value = lr.oursTex;
              m.material.uniforms.uDepthTex.value = lr.lDepthTex;
              m.material.uniforms.uSynthMaskTex.value = lr.synthTex;
              z.baseTextures.push(lr.oursTex, lr.lDepthTex, lr.synthTex);
            });
          }
        })
      );
    }
    await Promise.all(promises);
  }

  setSplitEnabled(enabled) {
    this.state.splitEnabled = enabled;
  }

  setSplitX(x) {
    this.state.splitX = THREE.MathUtils.clamp(x, 0.04, 0.96);
  }

  setLeftConfig(cfg) {
    this.state.leftConfig = { ...this.state.leftConfig, ...cfg };
  }

  setRightConfig(cfg) {
    this.state.rightConfig = { ...this.state.rightConfig, ...cfg };
  }

  setReliefProgress(val) {
    this.state.reliefProgress = val;
    this.state.targetRelief = val;
  }

  setExplode(val) {
    this.state.targetExplode = THREE.MathUtils.clamp(val, 0, 0.65);
  }

  setInpaintReveal(val) {
    this.state.inpaintReveal = THREE.MathUtils.clamp(val, 0, 1);
  }

  setRenderStyle(style) {
    this.state.renderStyle = style;
  }

  setLayerGap(val) {
    this.state.layerGap = THREE.MathUtils.clamp(val, 0.0, 0.45);
  }

  setLocalRelief(val) {
    this.state.localRelief = THREE.MathUtils.clamp(val, 0.0, 1.0);
  }

  setDepthScale(val) {
    this.state.depthScale = THREE.MathUtils.clamp(val, 0.15, 0.90);
  }

  setEnableSrBoost(v) {
    this.state.enableSrBoost = v;
  }

  setLoupeVisible(v) {
    this.state.loupeVisible = v;
  }

  setLightingMode(m) {
    this.state.lightingMode = m;
  }

  setContourPulse(v) {
    this.state.contourPulse = v;
  }

  triggerContourScan() {
    this.state.contourScanning = true;
    this.state.contourPulse = -0.15;
  }

  triggerInkWipe() {
    this.state.inkWipe = 0.0;
  }

  setCameraTarget(partial) {
    Object.assign(this.camTarget, partial);
  }

  resetCamera() {
    this.camTarget = { ...this.camHome };
  }

  playCinematic(presetKey) {
    const preset = CINEMATIC_PRESETS[presetKey];
    if (!preset) return;
    this.activeCinematic = presetKey;
    this.cinematicTime = 0;
  }

  stopCinematic() {
    this.activeCinematic = null;
  }

  getZoneStates() {
    return this.zones.map((z) => ({
      id: z.def.id,
      index: z.def.index,
      u0: z.def.u0,
      u1: z.def.u1,
      v0: z.def.v0,
      v1: z.def.v1,
      status: z.status,
    }));
  }

  getViewportNormalizedRect() {
    const { visW, visH } = this.getPanBounds(this.camCurrent.zoom);
    const u0 = THREE.MathUtils.clamp((this.camCurrent.panX - visW * 0.5) / this.planeW + 0.5, 0, 1);
    const u1 = THREE.MathUtils.clamp((this.camCurrent.panX + visW * 0.5) / this.planeW + 0.5, 0, 1);
    const v0 = THREE.MathUtils.clamp(0.5 - (this.camCurrent.panY + visH * 0.5) / this.planeH, 0, 1);
    const v1 = THREE.MathUtils.clamp(0.5 - (this.camCurrent.panY - visH * 0.5) / this.planeH, 0, 1);
    return { u0, u1, v0, v1 };
  }

  // ---- Built-in 60FPS WebM Video Recorder ----

  startRecording(onStop) {
    if (this.isRecording) return false;
    const stream = this.canvas.captureStream(60);
    const mimeCandidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";
    this.recordedChunks = [];
    this.mediaRecorder = new MediaRecorder(stream, {
      mimeType: mimeType || undefined,
      videoBitsPerSecond: 16_000_000,
    });
    this.mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) this.recordedChunks.push(e.data);
    };
    this.mediaRecorder.onstop = () => {
      const blob = new Blob(this.recordedChunks, { type: mimeType || "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      a.download = `guofeng-scroll-3d-${stamp}.webm`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      this.isRecording = false;
      if (onStop) onStop();
    };
    this.mediaRecorder.start(250);
    this.isRecording = true;
    return true;
  }

  stopRecording() {
    if (this.mediaRecorder && this.isRecording) this.mediaRecorder.stop();
  }

  captureCenterRoiDataUrl(cropSize = 360) {
    const srcW = this.canvas.width;
    const srcH = this.canvas.height;
    const size = Math.min(cropSize, srcW, srcH);
    const sx = Math.floor((srcW - size) / 2);
    const sy = Math.floor((srcH - size) / 2);
    const tmp = document.createElement("canvas");
    tmp.width = size;
    tmp.height = size;
    tmp.getContext("2d").drawImage(this.canvas, sx, sy, size, size, 0, 0, size, size);
    return tmp.toDataURL("image/jpeg", 0.94);
  }

  /** Draw the Guofeng Circular Loupe using the active center zone's Base vs Streamed UHD image. */
  renderLoupe(loupeCanvas, normX = 0.5, normY = 0.5) {
    if (!loupeCanvas || !this.zones.length) return;
    // Map screen point -> world X/Y -> find matching zone
    const { visW, visH } = this.getPanBounds(this.camCurrent.zoom);
    const wx = this.camCurrent.panX + (normX - 0.5) * visW;
    const wy = this.camCurrent.panY + (0.5 - normY) * visH;
    const zone =
      this.zones.find((z) => wx >= z.worldX0 && wx <= z.worldX1 && wy >= z.worldYBot && wy <= z.worldYTop && z.baseOrigImg) ||
      this.zones.find((z) => z.baseOrigImg);
    if (!zone || !zone.baseOrigImg) return;

    const lowImg = zone.baseOrigImg;
    const hiImg = zone.uhdImgEl || lowImg;
    const uvX = THREE.MathUtils.clamp((wx - zone.worldX0) / zone.width, 0.06, 0.94);
    const uvY = THREE.MathUtils.clamp((zone.worldYTop - wy) / zone.height, 0.06, 0.94);

    const ctx = loupeCanvas.getContext("2d");
    const size = loupeCanvas.width;
    const half = size / 2;
    ctx.clearRect(0, 0, size, size);

    const sampleFrac = 0.14;
    ctx.save();
    ctx.beginPath();
    ctx.arc(half, half, half - 3, 0, Math.PI * 2);
    ctx.clip();

    // Left: Low-res base texture zoomed
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, half, size);
    ctx.clip();
    const oW = lowImg.naturalWidth;
    const oH = lowImg.naturalHeight;
    const oCrop = Math.min(oW, oH) * sampleFrac;
    ctx.imageSmoothingEnabled = false;
    ctx.filter = "blur(0.75px)";
    ctx.drawImage(lowImg, uvX * oW - oCrop / 2, uvY * oH - oCrop / 2, oCrop, oCrop, 0, 0, size, size);
    ctx.restore();

    // Right: Streamed Ultra-HD detail texture
    ctx.save();
    ctx.beginPath();
    ctx.rect(half, 0, half, size);
    ctx.clip();
    const sW = hiImg.naturalWidth;
    const sH = hiImg.naturalHeight;
    const sCrop = Math.min(sW, sH) * sampleFrac;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.filter = "contrast(1.06)";
    ctx.drawImage(hiImg, uvX * sW - sCrop / 2, uvY * sH - sCrop / 2, sCrop, sCrop, 0, 0, size, size);
    ctx.restore();

    ctx.strokeStyle = "rgba(232, 202, 138, 0.9)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(half, 0);
    ctx.lineTo(half, size);
    ctx.stroke();

    ctx.font = '11px "Noto Serif SC", serif';
    ctx.fillStyle = "rgba(18, 20, 22, 0.76)";
    ctx.fillRect(14, size - 32, 74, 20);
    ctx.fillRect(half + 10, size - 32, 84, 20);
    ctx.fillStyle = "#e8dfd0";
    ctx.fillText("基础低清", 28, size - 18);
    ctx.fillStyle = "#f0c874";
    ctx.fillText("分区超清流式", half + 17, size - 18);
    ctx.restore();

    ctx.strokeStyle = "#c8a96e";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(half, half, half - 3, 0, Math.PI * 2);
    ctx.stroke();
  }

  _updateUniformsForPass(groupName, viewMode, depthSource, splitEnabled, clipSide, renderStyleOverride = null) {
    const zoomBoost = THREE.MathUtils.clamp((this.camCurrent.zoom - 1.1) / 1.6, 0.0, 1.0);
    const activeStyle = renderStyleOverride !== null && renderStyleOverride !== undefined ? renderStyleOverride : this.state.renderStyle;
    const useBaseline =
      groupName === "baseline" ||
      viewMode === 1 ||
      viewMode === 5 ||
      ((viewMode === 2 || viewMode === 3) && depthSource >= 0);

    for (const z of this.zones) {
      if (z.status !== "base" && z.status !== "loading-uhd" && z.status !== "uhd") continue;
      const apply = (mesh, isBaseline) => {
        const u = mesh.material.uniforms;
        u.uTime.value = this.elapsed;
        u.uDepthScale.value = this.state.depthScale;
        u.uRenderStyle.value = activeStyle;
        u.uLayerGap.value = this.state.layerGap;
        u.uLocalRelief.value = this.state.localRelief;
        u.uReliefProgress.value = viewMode === 1 || viewMode === 5 ? 0.0 : this.state.reliefProgress;
        u.uExplodeOffset.value = this.state.explode;
        u.uViewMode.value = viewMode;
        u.uDepthSource.value = depthSource;
        u.uUseComposed3D.value = this.state.useComposed3D ? 1.0 : 0.0;
        u.uEnableSrBoost.value = this.state.enableSrBoost && groupName === "ours" ? 1.0 : 0.0;
        u.uUhdLoaded.value = z.uhdBlend;
        u.uZoomBoost.value = zoomBoost;
        u.uInpaintReveal.value = this.state.inpaintReveal;
        u.uEnableWater.value = this.state.enableWater ? 1.0 : 0.0;
        u.uEnableAerial.value = this.state.enableAerial ? 1.0 : 0.0;
        u.uLightingMode.value = this.state.lightingMode;
        u.uContourPulse.value = this.state.contourPulse;
        u.uInkWipe.value = this.state.inkWipe;
        u.uEnableSplit.value = splitEnabled ? 1.0 : 0.0;
        u.uSplitX.value = this.state.splitX;
        u.uClipSide.value = clipSide;
        if (!isBaseline && mesh.userData) {
          u.uColorTex.value = groupName === "traditional" ? mesh.userData.tradTex : mesh.userData.oursTex;
        }
      };
      if (z.baselineMesh) apply(z.baselineMesh, true);
      z.layerMeshes.forEach((m) => apply(m, false));
    }

    return useBaseline;
  }

  _renderPass(groupName, viewMode, depthSource, splitEnabled, clipSide, renderStyleOverride = null) {
    const useBaseline = this._updateUniformsForPass(groupName, viewMode, depthSource, splitEnabled, clipSide, renderStyleOverride);
    const showAtmosphere = viewMode === 0 && !useBaseline;

    // 1. Lightweight overview backdrop ONLY while a visible zone is still loading
    // (hidden once loaded and during Exploded/Split views so no flat edge ever peeks out)
    const anyVisibleLoading = this.zones.some((z) => {
      const { visible } = this._zoneDistanceToViewport(z);
      return visible && (z.status === "unloaded" || z.status === "loading-base");
    });
    if (anyVisibleLoading && !splitEnabled && viewMode === 0 && this.state.explode < 0.01) {
      this.renderer.render(this.overviewScene, this.camera);
    }

    if (useBaseline) {
      this.renderer.clearDepth();
      this.renderer.render(this.baselineScene, this.camera);
      return;
    }

    // 2. Artifact-free strictly ordered Layer-by-Layer Depth-Cleared rendering!
    // Clearing depth between layers guarantees ZERO cross-layer poke-through & ZERO dark alpha fringes!
    for (let i = 0; i < this.layerScenes.length; i++) {
      this.renderer.clearDepth();
      this.renderer.render(this.layerScenes[i], this.camera);

      // Inter-layer flowing ink mist nestled between mountain layers
      if (showAtmosphere && this.state.enableMist && this.mistScenes[i]) {
        const mistMesh = this.mistScenes[i].children[0];
        if (mistMesh) {
          mistMesh.material.uniforms.uTime.value = this.elapsed;
          const zExp = (mistMesh.userData.layerIdx - (this.numLayers - 1) * 0.5) * this.state.explode;
          mistMesh.position.z = zExp;
        }
        this.renderer.render(this.mistScenes[i], this.camera);
      }

      // Soaring valley birds placed in mid-far depth -> genuinely occluded by closer layers!
      const birdLayerIdx = Math.max(1, Math.floor(this.layerScenes.length / 2) - 1);
      if (showAtmosphere && this.state.enableLife && i === birdLayerIdx) {
        this.renderer.render(this.birdsScene, this.camera);
      }
    }

    // Foreground drifting pine specks on top
    if (showAtmosphere && this.state.enableLife) {
      this.renderer.render(this.petalsScene, this.camera);
    }
  }

  _renderAllPasses() {
    this.renderer.clear();
    if (!this.state.splitEnabled) {
      this._renderPass(this.state.controlGroup, this.state.viewMode, this.state.depthSource, false, 0.0, this.state.renderStyle);
    } else {
      const ld = this.state.leftConfig.depthSource ?? this.state.depthSource;
      const rd = this.state.rightConfig.depthSource ?? this.state.depthSource;
      const ls = this.state.leftConfig.renderStyle ?? this.state.renderStyle;
      const rs = this.state.rightConfig.renderStyle ?? this.state.renderStyle;
      this._renderPass(this.state.leftConfig.group, this.state.leftConfig.viewMode, ld, true, -1.0, ls);
      this.renderer.clearDepth();
      this._renderPass(this.state.rightConfig.group, this.state.rightConfig.viewMode, rd, true, 1.0, rs);
    }
  }

  _updateLivingElements(dt) {
    if (!this.state.enableLife) return;
    for (const bird of this.birds) {
      const d = bird.userData;
      bird.position.x += d.speed * dt;
      if (bird.position.x > this.planeW * 0.55) bird.position.x = -this.planeW * 0.55;
      bird.position.y = d.baseY + Math.sin(this.elapsed * 1.4 + d.phase) * 0.03;
      const flap = Math.sin(this.elapsed * 8.2 + d.phase) * 0.52;
      d.leftWing.rotation.z = flap;
      d.rightWing.rotation.z = -flap;
    }
    if (this.petals) {
      const pos = this.petals.geometry.attributes.position;
      const { velocities } = this.petals.userData;
      for (let i = 0; i < velocities.length; i++) {
        const v = velocities[i];
        let x = pos.getX(i) + (v.vx + Math.sin(this.elapsed + v.phase) * 0.012) * dt;
        let y = pos.getY(i) + v.vy * dt;
        if (x > this.planeW * 0.54) x = -this.planeW * 0.54;
        if (y < -this.planeH * 0.54) y = this.planeH * 0.54;
        pos.setXY(i, x, y);
      }
      pos.needsUpdate = true;
    }
  }

  _handleKeyboardPan(dt) {
    if (!this.keysDown.size || this.activeCinematic) return;
    const speed = (1.6 / Math.max(0.7, this.camTarget.zoom)) * dt;
    let moved = false;
    if (this.keysDown.has("a") || this.keysDown.has("arrowleft")) {
      this.camTarget.panX -= speed;
      moved = true;
    }
    if (this.keysDown.has("d") || this.keysDown.has("arrowright")) {
      this.camTarget.panX += speed;
      moved = true;
    }
    if (this.keysDown.has("w") || this.keysDown.has("arrowup")) {
      this.camTarget.panY += speed;
      moved = true;
    }
    if (this.keysDown.has("s") || this.keysDown.has("arrowdown")) {
      this.camTarget.panY -= speed;
      moved = true;
    }
    if (moved) this._clampPan();
  }

  _animate() {
    requestAnimationFrame(() => this._animate());

    const dt = Math.min(0.05, this.clock.getDelta());
    this.elapsed += dt;

    this._frameCount++;
    this._fpsTimer += dt;
    if (this._fpsTimer >= 0.4) {
      this.fps = Math.round(this._frameCount / this._fpsTimer);
      this._frameCount = 0;
      this._fpsTimer = 0;
    }

    this._handleKeyboardPan(dt);

    if (this.activeCinematic) {
      const preset = CINEMATIC_PRESETS[this.activeCinematic];
      this.cinematicTime += dt;
      if (this.cinematicTime >= preset.duration) {
        this.activeCinematic = null;
      } else {
        preset.update(this.cinematicTime, this);
      }
    }

    const damp = 1 - Math.exp(-7.5 * dt);
    this.state.reliefProgress = THREE.MathUtils.lerp(
      this.state.reliefProgress,
      this.state.targetRelief,
      1 - Math.exp(-4.0 * dt)
    );
    this.state.explode = THREE.MathUtils.lerp(this.state.explode, this.state.targetExplode, damp);
    if (this.state.inkWipe < 1.0) this.state.inkWipe = Math.min(1.0, this.state.inkWipe + dt * 1.85);
    if (this.state.contourScanning) {
      this.state.contourPulse += dt * 0.58;
      if (this.state.contourPulse > 1.3) {
        this.state.contourScanning = false;
        this.state.contourPulse = -0.3;
      }
    }

    // Smoothly fade in UHD textures once streamed
    for (const z of this.zones) {
      if (z.status === "uhd" && z.uhdBlend < 1.0) {
        z.uhdBlend = Math.min(1.0, z.uhdBlend + dt * 2.8);
      }
    }

    const hoverYaw = this.state.hoverParallax && !this.activeCinematic ? -this.pointerNorm.x * 0.038 : 0;
    const hoverPitch = this.state.hoverParallax && !this.activeCinematic ? this.pointerNorm.y * 0.022 : 0;

    this.camCurrent.yaw = THREE.MathUtils.lerp(this.camCurrent.yaw, this.camTarget.yaw + hoverYaw, damp);
    this.camCurrent.pitch = THREE.MathUtils.lerp(this.camCurrent.pitch, this.camTarget.pitch + hoverPitch, damp);
    this.camCurrent.zoom = THREE.MathUtils.lerp(this.camCurrent.zoom, this.camTarget.zoom, damp);
    this.camCurrent.panX = THREE.MathUtils.lerp(this.camCurrent.panX, this.camTarget.panX, damp);
    this.camCurrent.panY = THREE.MathUtils.lerp(this.camCurrent.panY, this.camTarget.panY, damp);

    const baseDist = 3.05 / this.camCurrent.zoom;
    const cx = Math.sin(this.camCurrent.yaw) * Math.cos(this.camCurrent.pitch) * baseDist + this.camCurrent.panX;
    const cy = Math.sin(this.camCurrent.pitch) * baseDist + this.camCurrent.panY;
    const cz = Math.cos(this.camCurrent.yaw) * Math.cos(this.camCurrent.pitch) * baseDist;
    this.camera.position.set(cx, cy, cz);
    this.camera.lookAt(this.camCurrent.panX, this.camCurrent.panY, 0);

    // Periodically evaluate viewport-driven partitioned zone streaming (every 180ms)
    this._streamTimer += dt;
    if (this._streamTimer >= 0.18) {
      this._streamTimer = 0;
      this._updateZoneStreaming(false);
    }

    this._updateLivingElements(dt);

    if (this.state.enableDof && this.rt) {
      this.renderer.setRenderTarget(this.rt);
      this._renderAllPasses();
      this.renderer.setRenderTarget(null);
      this.renderer.clear();
      this.dofMat.uniforms.uColorTex.value = this.rt.texture;
      this.dofMat.uniforms.uDepthTex.value = this.rt.depthTexture;
      this.dofMat.uniforms.uFocusDepth.value = this.state.focusDepth;
      this.dofMat.uniforms.uAperture.value = this.state.dofAperture;
      this.renderer.render(this.dofScene, this.dofCamera);
    } else {
      this.renderer.setRenderTarget(null);
      this._renderAllPasses();
    }

    if (this.onStateChange) {
      const zoomBoost = THREE.MathUtils.clamp((this.camCurrent.zoom - 1.1) / 1.6, 0.0, 1.0);
      this.onStateChange({
        fps: this.fps,
        yawDeg: ((this.camCurrent.yaw * 180) / Math.PI).toFixed(1),
        pitchDeg: ((this.camCurrent.pitch * 180) / Math.PI).toFixed(1),
        zoom: this.camCurrent.zoom,
        zoomBoostPct: Math.round(zoomBoost * 100),
        activeCinematic: this.activeCinematic,
        splitEnabled: this.state.splitEnabled,
        splitX: this.state.splitX,
        loupeVisible: this.state.loupeVisible,
        zones: this.getZoneStates(),
        viewportRect: this.getViewportNormalizedRect(),
      });
    }
  }
}
