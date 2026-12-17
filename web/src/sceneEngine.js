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

export class GuofengSceneEngine {
  constructor(canvas, onStateChange = null) {
    this.canvas = canvas;
    this.onStateChange = onStateChange;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true, // Needed for ROI capture & clean screenshots
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x111315, 1);
    this.renderer.autoClear = false;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.1, 30);
    this.camera.position.set(0, 0, 3.0);

    // Offscreen render target + DepthTexture for Cinematic Bokeh DOF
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
        uCameraFar: { value: 30.0 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.dofMat);
    this.dofScene.add(quad);

    // Scene groups
    this.rootGroup = new THREE.Group();
    this.scene.add(this.rootGroup);
    this.layeredGroup = new THREE.Group();
    this.baselineGroup = new THREE.Group();
    this.mistGroup = new THREE.Group();
    this.lifeGroup = new THREE.Group();
    this.rootGroup.add(this.layeredGroup);
    this.rootGroup.add(this.baselineGroup);
    this.rootGroup.add(this.mistGroup);
    this.rootGroup.add(this.lifeGroup);

    // Assets & meshes
    this.manifest = null;
    this.textures = [];
    this.layerMeshes = [];
    this.baselineMesh = null;
    this.mistMeshes = [];
    this.birds = [];
    this.petals = null;
    this.origImageEl = null;
    this.srImageEl = null;

    // Interactive state
    this.state = {
      viewMode: 0, // 0=3D, 1=Original, 2=InkDepth, 3=ColorDepth, 4=SynthHighlight
      controlGroup: "ours", // "ours" | "traditional" | "baseline"
      splitEnabled: false,
      splitX: 0.5,
      leftConfig: { group: "baseline", viewMode: 0 },
      rightConfig: { group: "ours", viewMode: 0 },

      depthScale: 0.52,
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
      dofAperture: 0.52,
      lightingMode: 0, // 0=Natural, 1=Dawn, 2=Sunlit, 3=Dusk
      hoverParallax: true,

      contourPulse: -0.3,
      contourScanning: false,
      inkWipe: 1.0,
      loupeVisible: false,
    };

    // Camera spring target & current state
    this.camTarget = { yaw: 0, pitch: 0, zoom: 1.05, panX: 0, panY: 0 };
    this.camCurrent = { yaw: 0, pitch: 0, zoom: 1.05, panX: 0, panY: 0 };
    this.pointerNorm = { x: 0, y: 0 };

    // Active cinematic playback
    this.activeCinematic = null;
    this.cinematicTime = 0;

    // Video recorder
    this.mediaRecorder = null;
    this.recordedChunks = [];
    this.isRecording = false;

    // Timing & FPS
    this.clock = new THREE.Clock();
    this.elapsed = 0;
    this.fps = 60;
    this._frameCount = 0;
    this._fpsTimer = 0;

    this._initInputListeners();
    this._handleResize();
    window.addEventListener("resize", () => this._handleResize());
    this._animate();
  }

  _initInputListeners() {
    let dragging = false;
    let dragMode = "orbit";
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.canvas.addEventListener("pointerdown", (e) => {
      if (this.activeCinematic) this.stopCinematic();
      dragging = true;
      dragMode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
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

      if (dragMode === "orbit") {
        // Large-angle safe orbit (+/- 24 deg yaw, +/- 15 deg pitch)
        this.camTarget.yaw = THREE.MathUtils.clamp(this.camTarget.yaw - dx * 1.45, -0.44, 0.44);
        this.camTarget.pitch = THREE.MathUtils.clamp(this.camTarget.pitch + dy * 0.95, -0.28, 0.28);
      } else {
        const panLimit = 0.45 * this.camTarget.zoom;
        this.camTarget.panX = THREE.MathUtils.clamp(
          this.camTarget.panX - dx * (1.8 / this.camTarget.zoom),
          -panLimit,
          panLimit
        );
        this.camTarget.panY = THREE.MathUtils.clamp(
          this.camTarget.panY + dy * (1.4 / this.camTarget.zoom),
          -panLimit * 0.75,
          panLimit * 0.75
        );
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
        this.camTarget.zoom = THREE.MathUtils.clamp(this.camTarget.zoom * factor, 0.72, 3.8);
      },
      { passive: false }
    );

    this.canvas.addEventListener("dblclick", () => this.resetCamera());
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

  _disposeCurrentScene() {
    for (const grp of [this.layeredGroup, this.baselineGroup, this.mistGroup, this.lifeGroup]) {
      while (grp.children.length > 0) {
        const obj = grp.children.pop();
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
          else obj.material.dispose();
        }
      }
    }
    this.textures.forEach((t) => t.dispose());
    this.textures = [];
    this.layerMeshes = [];
    this.baselineMesh = null;
    this.mistMeshes = [];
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
          this.textures.push(tex);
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
    const base = manifest.baseUrl || `/assets/scenes/${manifest.id}`;
    const cacheBust = `?v=${Date.now()}`;
    const u = (f) => `${base}/${f}${cacheBust}`;

    // Load shared maps in parallel
    const [
      origTex,
      srTex,
      detailHfTex,
      paperGrainTex,
      depthTex,
      depthInkTex,
      depthColorTex,
      normalTex,
      waterMaskTex,
      inpaintAllTex,
      origImg,
      srImg,
    ] = await Promise.all([
      this._loadTexture(u(manifest.assets.original), true),
      this._loadTexture(u(manifest.assets.originalSr), true),
      this._loadTexture(u(manifest.assets.detailHf), false),
      this._loadTexture(u(manifest.assets.paperGrain), false),
      this._loadTexture(u(manifest.assets.depth), false),
      this._loadTexture(u(manifest.assets.depthInk), true),
      this._loadTexture(u(manifest.assets.depthColor), true),
      this._loadTexture(u(manifest.assets.normal), false),
      this._loadTexture(u(manifest.assets.waterMask), false),
      this._loadTexture(u(manifest.assets.inpaintMaskAll), false),
      this._loadHtmlImage(u(manifest.assets.original)),
      this._loadHtmlImage(u(manifest.assets.originalSr)),
    ]);

    paperGrainTex.wrapS = THREE.RepeatWrapping;
    paperGrainTex.wrapT = THREE.RepeatWrapping;
    this.origImageEl = origImg;
    this.srImageEl = srImg;

    // Painting plane dimensions normalized to height = 2.0
    const planeH = 2.0;
    const planeW = planeH * (manifest.aspect || 1.6);
    this.planeW = planeW;
    this.planeH = planeH;

    // Dense curved surface mesh (200 x 140 subdivisions for smooth mountain reliefs)
    const segX = 200;
    const segY = Math.max(96, Math.round(segX / (manifest.aspect || 1.6)));

    const createUniforms = (colorTex, layerDepthTex, synthMaskTex, layerIdx, isBaseline) => ({
      uColorTex: { value: colorTex },
      uSrTex: { value: srTex },
      uDetailHfTex: { value: detailHfTex },
      uPaperGrainTex: { value: paperGrainTex },
      uDepthTex: { value: layerDepthTex },
      uDepthInkTex: { value: depthInkTex },
      uDepthColorTex: { value: depthColorTex },
      uNormalTex: { value: normalTex },
      uWaterMaskTex: { value: waterMaskTex },
      uSynthMaskTex: { value: synthMaskTex },
      uResolution: { value: new THREE.Vector2(manifest.width, manifest.height) },
      uTime: { value: 0 },
      uDepthScale: { value: this.state.depthScale },
      uReliefProgress: { value: 1.0 },
      uExplodeOffset: { value: 0.0 },
      uLayerIndex: { value: layerIdx },
      uTotalLayers: { value: manifest.layers.length },
      uIsBaseline: { value: isBaseline ? 1.0 : 0.0 },
      uIsBackground: { value: isBaseline || layerIdx === 0 ? 1.0 : 0.0 },
      uViewMode: { value: 0 },
      uEnableSrBoost: { value: 1.0 },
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

    // ---- 1. Control Group A: Baseline Single Continuous Depth Mesh ----
    const baseGeo = new THREE.PlaneGeometry(planeW, planeH, segX, segY);
    const baseMat = new THREE.ShaderMaterial({
      vertexShader: LAYER_VERTEX_SHADER,
      fragmentShader: LAYER_FRAGMENT_SHADER,
      uniforms: createUniforms(origTex, depthTex, inpaintAllTex, 0, true),
      transparent: false,
      side: THREE.DoubleSide,
    });
    this.baselineMesh = new THREE.Mesh(baseGeo, baseMat);
    this.baselineGroup.add(this.baselineMesh);

    // ---- 2. Layered Meshes (Ours: LaMa & Control Group B: Traditional) ----
    const layerTextures = await Promise.all(
      manifest.layers.map(async (layer) => {
        const [oursTex, tradTex, lDepthTex, synthTex] = await Promise.all([
          this._loadTexture(u(layer.oursTexture), true),
          this._loadTexture(u(layer.tradTexture), true),
          this._loadTexture(u(layer.depthTexture), false),
          this._loadTexture(u(layer.synthMask), false),
        ]);
        return { layer, oursTex, tradTex, lDepthTex, synthTex };
      })
    );

    layerTextures.forEach(({ layer, oursTex, tradTex, lDepthTex, synthTex }, idx) => {
      const geo = new THREE.PlaneGeometry(planeW, planeH, segX, segY);
      const mat = new THREE.ShaderMaterial({
        vertexShader: LAYER_VERTEX_SHADER,
        fragmentShader: LAYER_FRAGMENT_SHADER,
        uniforms: createUniforms(oursTex, lDepthTex, synthTex, idx, false),
        transparent: idx > 0,
        depthWrite: true,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = idx;
      mesh.userData = { oursTex, tradTex, depthMean: layer.depthMean, index: idx };
      this.layeredGroup.add(mesh);
      this.layerMeshes.push(mesh);
    });

    // ---- 3. Inter-Layer Volumetric Flowing Ink Mist ----
    const mistColor = manifest.style === "blue-green"
      ? new THREE.Color(0xe6dfd0)
      : new THREE.Color(0xede8dc);
    const numLayers = manifest.layers.length;
    for (let i = 0; i < numLayers - 1; i++) {
      const dMid = 0.5 * (manifest.layers[i].depthMean + manifest.layers[i + 1].depthMean);
      const mistGeo = new THREE.PlaneGeometry(planeW * 1.06, planeH * 0.92);
      const mistMat = new THREE.ShaderMaterial({
        vertexShader: MIST_VERTEX_SHADER,
        fragmentShader: MIST_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0.22 - i * 0.04 },
          uSeed: { value: i * 1.37 + 0.5 },
          uColor: { value: mistColor },
        },
        transparent: true,
        depthWrite: false,
      });
      const mistMesh = new THREE.Mesh(mistGeo, mistMat);
      mistMesh.userData = { baseDepth: dMid, layerIdx: i + 0.5 };
      mistMesh.renderOrder = 20 + i;
      this.mistGroup.add(mistMesh);
      this.mistMeshes.push(mistMesh);
    }

    // ---- 4. 3D Depth-Occluded Distant Birds & Drifting Pine Needles ----
    this._buildLivingElements(planeW, planeH);

    // Trigger opening 2D -> 3D relief entrance
    this.state.reliefProgress = 0.0;
    this.state.targetRelief = 1.0;
    this.resetCamera();
    this.triggerInkWipe();
  }

  _buildLivingElements(planeW, planeH) {
    // Silhouette birds soaring through mid-far valley (will be genuinely occluded by foreground peaks!)
    const birdMat = new THREE.MeshBasicMaterial({
      color: 0x26292b,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
    });

    for (let i = 0; i < 6; i++) {
      const bird = new THREE.Group();
      const wingGeo = new THREE.BufferGeometry();
      wingGeo.setAttribute(
        "position",
        new THREE.Float32BufferAttribute([0, 0, 0, 0.032, 0.009, 0, 0.015, -0.003, 0], 3)
      );
      const leftWing = new THREE.Mesh(wingGeo, birdMat);
      const rightWing = new THREE.Mesh(wingGeo, birdMat);
      rightWing.scale.x = -1;
      bird.add(leftWing, rightWing);

      const scale = 0.55 + Math.random() * 0.55;
      bird.scale.setScalar(scale);
      bird.userData = {
        leftWing,
        rightWing,
        speed: 0.09 + Math.random() * 0.06,
        phase: Math.random() * Math.PI * 2,
        baseY: 0.25 + Math.random() * 0.45,
        startX: -planeW * 0.55 + Math.random() * planeW,
        depthZ: -0.08 + Math.random() * 0.14, // mid-far depth so near trees/peaks occlude them
      };
      bird.position.set(bird.userData.startX, bird.userData.baseY, bird.userData.depthZ);
      this.lifeGroup.add(bird);
      this.birds.push(bird);
    }

    // Foreground drifting pine needles / ink specks
    const count = 42;
    const positions = new Float32Array(count * 3);
    const velocities = [];
    for (let i = 0; i < count; i++) {
      positions[i * 3] = (Math.random() - 0.5) * planeW * 1.1;
      positions[i * 3 + 1] = (Math.random() - 0.5) * planeH;
      positions[i * 3 + 2] = 0.22 + Math.random() * 0.22;
      velocities.push({
        vx: 0.035 + Math.random() * 0.04,
        vy: -0.035 - Math.random() * 0.035,
        phase: Math.random() * Math.PI * 2,
      });
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const pMat = new THREE.PointsMaterial({
      color: 0x3b483d,
      size: 0.018,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    this.petals = new THREE.Points(pGeo, pMat);
    this.petals.userData = { velocities, planeW, planeH };
    this.lifeGroup.add(this.petals);
  }

  // ---- Public State Setters ----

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

  setDepthScale(val) {
    this.state.depthScale = THREE.MathUtils.clamp(val, 0.15, 0.95);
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
    this.camTarget = { yaw: 0, pitch: 0, zoom: 1.05, panX: 0, panY: 0 };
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

  // ---- Built-in 60FPS WebM Video Recorder ----

  startRecording(onStop) {
    if (this.isRecording) return false;
    const stream = this.canvas.captureStream(60);
    const mimeCandidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
    ];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";
    this.recordedChunks = [];
    this.mediaRecorder = new MediaRecorder(stream, {
      mimeType: mimeType || undefined,
      videoBitsPerSecond: 14_000_000, // Crisp 14 Mbps 60FPS video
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
    if (this.mediaRecorder && this.isRecording) {
      this.mediaRecorder.stop();
    }
  }

  /** Capture center zoomed viewport crop as base64 JPEG for local 4060 ROI super-resolution. */
  captureCenterRoiDataUrl(cropSize = 360) {
    const srcW = this.canvas.width;
    const srcH = this.canvas.height;
    const size = Math.min(cropSize, srcW, srcH);
    const sx = Math.floor((srcW - size) / 2);
    const sy = Math.floor((srcH - size) / 2);
    const tmp = document.createElement("canvas");
    tmp.width = size;
    tmp.height = size;
    const ctx = tmp.getContext("2d");
    ctx.drawImage(this.canvas, sx, sy, size, size, 0, 0, size, size);
    return tmp.toDataURL("image/jpeg", 0.94);
  }

  /** Draw the Guofeng Circular Loupe comparing raw low-res zoom (left) vs dynamic SR (right). */
  renderLoupe(loupeCanvas, normX = 0.5, normY = 0.5) {
    if (!this.origImageEl || !this.srImageEl || !loupeCanvas) return;
    const ctx = loupeCanvas.getContext("2d");
    const size = loupeCanvas.width;
    const half = size / 2;
    ctx.clearRect(0, 0, size, size);

    // Map screen normalized coords + current camera pan/zoom onto painting UV
    const zoom = Math.max(1.0, this.camCurrent.zoom);
    const uvX = THREE.MathUtils.clamp(
      0.5 + (normX - 0.5) / zoom + this.camCurrent.panX / (this.planeW || 3.2),
      0.08,
      0.92
    );
    const uvY = THREE.MathUtils.clamp(
      0.5 + (normY - 0.5) / zoom - this.camCurrent.panY / (this.planeH || 2.0),
      0.08,
      0.92
    );

    const sampleFrac = 0.085; // High magnification detail patch
    const oW = this.origImageEl.naturalWidth;
    const oH = this.origImageEl.naturalHeight;
    const sW = this.srImageEl.naturalWidth;
    const sH = this.srImageEl.naturalHeight;

    // Circular clip
    ctx.save();
    ctx.beginPath();
    ctx.arc(half, half, half - 3, 0, Math.PI * 2);
    ctx.clip();

    // Left half: Original low-res magnified (intentionally showing softer pixel interpolation)
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, half, size);
    ctx.clip();
    const oCropW = oW * sampleFrac;
    const oCropH = oCropW;
    ctx.imageSmoothingEnabled = false;
    ctx.filter = "blur(0.75px)";
    ctx.drawImage(
      this.origImageEl,
      uvX * oW - oCropW / 2,
      uvY * oH - oCropH / 2,
      oCropW,
      oCropH,
      0,
      0,
      size,
      size
    );
    ctx.restore();

    // Right half: Dynamic Super-Resolution enhanced detail
    ctx.save();
    ctx.beginPath();
    ctx.rect(half, 0, half, size);
    ctx.clip();
    const sCropW = sW * sampleFrac;
    const sCropH = sCropW;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.filter = "contrast(1.06)";
    ctx.drawImage(
      this.srImageEl,
      uvX * sW - sCropW / 2,
      uvY * sH - sCropH / 2,
      sCropW,
      sCropH,
      0,
      0,
      size,
      size
    );
    ctx.restore();

    // Center divider hairline
    ctx.strokeStyle = "rgba(232, 202, 138, 0.9)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(half, 0);
    ctx.lineTo(half, size);
    ctx.stroke();

    // Crisp micro labels inside loupe
    ctx.font = '11px "Noto Serif SC", serif';
    ctx.fillStyle = "rgba(18, 20, 22, 0.72)";
    ctx.fillRect(14, size - 32, 74, 20);
    ctx.fillRect(half + 10, size - 32, 82, 20);
    ctx.fillStyle = "#e8dfd0";
    ctx.fillText("原始放大", 26, size - 18);
    ctx.fillStyle = "#f0c874";
    ctx.fillText("超分动态补强", half + 17, size - 18);

    ctx.restore();

    // Outer bronze-gold & cinnabar double ring
    ctx.strokeStyle = "#c8a96e";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(half, half, half - 3, 0, Math.PI * 2);
    ctx.stroke();
  }

  _configurePass(groupName, viewMode, splitEnabled, clipSide) {
    const zoomBoost = THREE.MathUtils.clamp((this.camCurrent.zoom - 1.15) / 1.55, 0.0, 1.0);
    const useBaseline = groupName === "baseline" || viewMode === 1;

    this.baselineGroup.visible = useBaseline;
    this.layeredGroup.visible = !useBaseline;

    const applyUniforms = (mesh, isBaseline) => {
      const u = mesh.material.uniforms;
      u.uTime.value = this.elapsed;
      u.uDepthScale.value = this.state.depthScale;
      u.uReliefProgress.value = viewMode === 1 ? 0.0 : this.state.reliefProgress;
      u.uExplodeOffset.value = this.state.explode;
      u.uViewMode.value = viewMode;
      u.uEnableSrBoost.value = this.state.enableSrBoost && groupName === "ours" ? 1.0 : 0.0;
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

    if (this.baselineMesh) applyUniforms(this.baselineMesh, true);
    for (const m of this.layerMeshes) applyUniforms(m, false);

    // Update mist planes along exploded depth
    const showAtmosphere = viewMode === 0 && !useBaseline;
    this.mistGroup.visible = this.state.enableMist && showAtmosphere;
    if (this.mistGroup.visible) {
      const total = this.manifest ? this.manifest.layers.length : 4;
      for (const mist of this.mistMeshes) {
        mist.material.uniforms.uTime.value = this.elapsed;
        const zRelief = (mist.userData.baseDepth - 0.5) * this.state.depthScale * this.state.reliefProgress;
        const zExp = (mist.userData.layerIdx - (total - 1) * 0.5) * this.state.explode;
        mist.position.z = zRelief + zExp;
      }
    }

    this.lifeGroup.visible = this.state.enableLife && showAtmosphere;
  }

  _updateLivingElements(dt) {
    if (!this.lifeGroup.visible) return;
    const pw = this.planeW || 3.2;
    for (const bird of this.birds) {
      const d = bird.userData;
      bird.position.x += d.speed * dt;
      if (bird.position.x > pw * 0.62) bird.position.x = -pw * 0.62;
      bird.position.y = d.baseY + Math.sin(this.elapsed * 1.4 + d.phase) * 0.035;
      const flap = Math.sin(this.elapsed * 8.5 + d.phase) * 0.55;
      d.leftWing.rotation.z = flap;
      d.rightWing.rotation.z = -flap;
    }

    if (this.petals) {
      const pos = this.petals.geometry.attributes.position;
      const { velocities, planeW, planeH } = this.petals.userData;
      for (let i = 0; i < velocities.length; i++) {
        const v = velocities[i];
        let x = pos.getX(i) + (v.vx + Math.sin(this.elapsed + v.phase) * 0.015) * dt;
        let y = pos.getY(i) + v.vy * dt;
        if (x > planeW * 0.58) x = -planeW * 0.58;
        if (y < -planeH * 0.55) y = planeH * 0.55;
        pos.setXY(i, x, y);
      }
      pos.needsUpdate = true;
    }
  }

  _renderSceneToCurrentTarget() {
    this.renderer.clear();
    if (!this.state.splitEnabled) {
      this._configurePass(this.state.controlGroup, this.state.viewMode, false, 0.0);
      this.renderer.render(this.scene, this.camera);
    } else {
      // Left pass
      this._configurePass(this.state.leftConfig.group, this.state.leftConfig.viewMode, true, -1.0);
      this.renderer.render(this.scene, this.camera);
      // Right pass (clear depth so right side layers sort cleanly)
      this.renderer.clearDepth();
      this._configurePass(this.state.rightConfig.group, this.state.rightConfig.viewMode, true, 1.0);
      this.renderer.render(this.scene, this.camera);
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());

    const dt = Math.min(0.05, this.clock.getDelta());
    this.elapsed += dt;

    // FPS telemetry
    this._frameCount++;
    this._fpsTimer += dt;
    if (this._fpsTimer >= 0.4) {
      this.fps = Math.round(this._frameCount / this._fpsTimer);
      this._frameCount = 0;
      this._fpsTimer = 0;
    }

    // Active cinematic camera choreography
    if (this.activeCinematic) {
      const preset = CINEMATIC_PRESETS[this.activeCinematic];
      this.cinematicTime += dt;
      if (this.cinematicTime >= preset.duration) {
        this.activeCinematic = null;
      } else {
        preset.update(this.cinematicTime, this);
      }
    }

    // Smooth transitions
    const damp = 1 - Math.exp(-7.5 * dt);
    this.state.reliefProgress = THREE.MathUtils.lerp(this.state.reliefProgress, this.state.targetRelief, 1 - Math.exp(-4.0 * dt));
    this.state.explode = THREE.MathUtils.lerp(this.state.explode, this.state.targetExplode, damp);
    if (this.state.inkWipe < 1.0) {
      this.state.inkWipe = Math.min(1.0, this.state.inkWipe + dt * 1.85);
    }
    if (this.state.contourScanning) {
      this.state.contourPulse += dt * 0.58;
      if (this.state.contourPulse > 1.3) {
        this.state.contourScanning = false;
        this.state.contourPulse = -0.3;
      }
    }

    // Subtle mouse hover parallax (disabled while playing cinematic)
    const hoverYaw = this.state.hoverParallax && !this.activeCinematic ? -this.pointerNorm.x * 0.045 : 0;
    const hoverPitch = this.state.hoverParallax && !this.activeCinematic ? this.pointerNorm.y * 0.025 : 0;

    this.camCurrent.yaw = THREE.MathUtils.lerp(this.camCurrent.yaw, this.camTarget.yaw + hoverYaw, damp);
    this.camCurrent.pitch = THREE.MathUtils.lerp(this.camCurrent.pitch, this.camTarget.pitch + hoverPitch, damp);
    this.camCurrent.zoom = THREE.MathUtils.lerp(this.camCurrent.zoom, this.camTarget.zoom, damp);
    this.camCurrent.panX = THREE.MathUtils.lerp(this.camCurrent.panX, this.camTarget.panX, damp);
    this.camCurrent.panY = THREE.MathUtils.lerp(this.camCurrent.panY, this.camTarget.panY, damp);

    // Position orbit camera smoothly around the painting center
    const baseDist = 3.15 / this.camCurrent.zoom;
    const cx = Math.sin(this.camCurrent.yaw) * Math.cos(this.camCurrent.pitch) * baseDist + this.camCurrent.panX;
    const cy = Math.sin(this.camCurrent.pitch) * baseDist + this.camCurrent.panY;
    const cz = Math.cos(this.camCurrent.yaw) * Math.cos(this.camCurrent.pitch) * baseDist;
    this.camera.position.set(cx, cy, cz);
    this.camera.lookAt(this.camCurrent.panX, this.camCurrent.panY, 0);

    this._updateLivingElements(dt);

    // Render directly or via Depth-Aware Bokeh DOF pass
    if (this.state.enableDof && this.rt) {
      this.renderer.setRenderTarget(this.rt);
      this._renderSceneToCurrentTarget();

      this.renderer.setRenderTarget(null);
      this.renderer.clear();
      this.dofMat.uniforms.uColorTex.value = this.rt.texture;
      this.dofMat.uniforms.uDepthTex.value = this.rt.depthTexture;
      this.dofMat.uniforms.uFocusDepth.value = this.state.focusDepth;
      this.dofMat.uniforms.uAperture.value = this.state.dofAperture;
      this.renderer.render(this.dofScene, this.dofCamera);
    } else {
      this.renderer.setRenderTarget(null);
      this._renderSceneToCurrentTarget();
    }

    if (this.onStateChange) {
      const zoomBoost = THREE.MathUtils.clamp((this.camCurrent.zoom - 1.15) / 1.55, 0.0, 1.0);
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
      });
    }
  }
}
