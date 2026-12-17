/**
 * Custom GLSL shaders for Guofeng Scroll 3D:
 *  1. Multi-layer continuous curved surface shader (relief, explode, zoom LOD,
 *     inpaint growth reveal, water ripples, normal relighting, contour pulse, view modes)
 *  2. Inter-layer volumetric ink mist shader
 *  3. Screen-space depth-aware Cinematic Bokeh DOF (Rack Focus) shader
 */

export const LAYER_VERTEX_SHADER = /* glsl */ `
uniform sampler2D uDepthTex;
uniform float uDepthScale;
uniform float uReliefProgress;
uniform float uExplodeOffset;
uniform float uLayerIndex;
uniform float uTotalLayers;
uniform float uIsBaseline;

varying vec2 vUv;
varying float vDepth;
varying float vWorldZ;
varying vec4 vClipPos;

void main() {
  vUv = uv;
  float d = texture2D(uDepthTex, uv).r;
  vDepth = d;

  // Continuous 3D curved topography (not flat cardboard!)
  // uReliefProgress smoothly raises the painting from 2D paper (0) into 3D space (1)
  float reliefZ = (d - 0.5) * uDepthScale * uReliefProgress;

  // Slight layer Z bias to prevent z-fighting between adjacent curved surfaces
  float layerBias = (uIsBaseline > 0.5) ? 0.0 : (uLayerIndex * 0.008);

  // Exploded 3D view separates layers smoothly along Z
  float centeredLayer = uLayerIndex - (uTotalLayers - 1.0) * 0.5;
  float explodeZ = (uIsBaseline > 0.5) ? 0.0 : (centeredLayer * uExplodeOffset);

  vec3 displaced = position;
  displaced.z += reliefZ + layerBias + explodeZ;

  vec4 mvPosition = modelViewMatrix * vec4(displaced, 1.0);
  vWorldZ = -mvPosition.z;
  vClipPos = projectionMatrix * mvPosition;
  gl_Position = vClipPos;
}
`;

export const LAYER_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

uniform sampler2D uColorTex;
uniform sampler2D uSrTex;
uniform sampler2D uDetailHfTex;
uniform sampler2D uPaperGrainTex;
uniform sampler2D uDepthTex;
uniform sampler2D uDepthInkTex;
uniform sampler2D uDepthColorTex;
uniform sampler2D uNormalTex;
uniform sampler2D uWaterMaskTex;
uniform sampler2D uSynthMaskTex;

uniform vec2 uResolution;
uniform float uTime;
uniform int uViewMode;        // 0=3D, 1=Original, 2=InkDepth, 3=ColorDepth, 4=SynthHighlight
uniform float uIsBaseline;
uniform float uEnableSrBoost; // 0 or 1
uniform float uZoomBoost;     // 0..1 computed from camera zoom
uniform float uInpaintReveal; // 0=black occlusion hole, 1=fully synthesized LaMa ink growth
uniform float uEnableWater;
uniform float uEnableAerial;
uniform int uLightingMode;    // 0=Natural, 1=DawnMist, 2=SunlitQinglv, 3=Dusk
uniform float uContourPulse;  // -0.2..1.3 sweeping topographic contour wave
uniform float uInkWipe;       // 0..1 ink-wash transition progress
uniform float uEnableSplit;   // 0 or 1
uniform float uSplitX;        // 0..1 screen X split ratio
uniform float uClipSide;      // -1=left only, 1=right only, 0=full screen
uniform float uIsBackground;  // 1 for layer 0 or baseline

varying vec2 vUv;
varying float vDepth;
varying float vWorldZ;
varying vec4 vClipPos;

// Compact value noise for organic ink-growth & ink-wipe borders
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
  // Screen-space normalized X for split-screen wipe
  vec2 ndc = vClipPos.xy / max(vClipPos.w, 1e-5);
  float screenX = ndc.x * 0.5 + 0.5;
  float screenY = ndc.y * 0.5 + 0.5;

  if (uEnableSplit > 0.5) {
    if (uClipSide < -0.5 && screenX > uSplitX) discard;
    if (uClipSide > 0.5 && screenX < uSplitX) discard;
  }

  vec4 baseSample = texture2D(uColorTex, vUv);
  float alpha = (uIsBackground > 0.5) ? 1.0 : baseSample.a;
  if (alpha < 0.03) discard;

  vec3 col = baseSample.rgb;
  float synth = texture2D(uSynthMaskTex, vUv).r;

  // ---- Dynamic Zoom Detail Enhancement (Multi-Scale LOD + Unsharp + Xuan Paper Grain) ----
  if (uEnableSrBoost > 0.5 && uZoomBoost > 0.01 && uViewMode == 0) {
    vec3 srCol = texture2D(uSrTex, vUv).rgb;
    vec3 hf = (texture2D(uDetailHfTex, vUv).rgb - 0.5) * 1.15;
    float paper = (texture2D(uPaperGrainTex, vUv * 5.0).r - 0.5) * 0.075;

    // Blend SR color on non-occluded regions (keep LaMa synthesized color intact on occluded bands)
    float visWeight = 1.0 - smoothstep(0.15, 0.65, synth);
    vec3 enhanced = mix(col, srCol, uZoomBoost * 0.72 * visWeight);

    // Subtle adaptive ink edge crispness + tactile paper micro-fiber
    enhanced += hf * (uZoomBoost * 0.34);
    enhanced += vec3(paper, paper * 0.96, paper * 0.88) * uZoomBoost;
    col = clamp(enhanced, 0.0, 1.0);
  }

  // ---- Water Micro-Ripple Shimmer (strictly inside detected calm water basins) ----
  if (uEnableWater > 0.5 && uViewMode == 0) {
    float water = texture2D(uWaterMaskTex, vUv).r;
    if (water > 0.04) {
      float wave1 = sin(vUv.y * 160.0 + uTime * 2.1 + sin(vUv.x * 38.0 + uTime * 0.7) * 2.2);
      float wave2 = sin(vUv.y * 95.0 - uTime * 1.4 + vUv.x * 52.0);
      float shimmer = (wave1 * 0.55 + wave2 * 0.45);
      // Horizontal micro-distortion reflection + soft specular gleam
      vec2 rippleUv = vUv + vec2(shimmer * 0.0014 * water, 0.0);
      vec3 rippleCol = texture2D(uColorTex, clamp(rippleUv, 0.001, 0.999)).rgb;
      col = mix(col, rippleCol, water * 0.55);
      float gleam = smoothstep(0.62, 0.98, shimmer) * water * 0.085;
      col += vec3(gleam * 0.95, gleam * 0.98, gleam * 0.88);
    }
  }

  // ---- Normal-Mapped Museum Relighting (0=Natural, 1=Dawn, 2=Sunlit, 3=Dusk) ----
  if (uViewMode == 0 && uLightingMode > 0) {
    vec3 n = normalize(texture2D(uNormalTex, vUv).rgb * 2.0 - 1.0);
    if (uLightingMode == 1) {
      // Dawn Mist (晨雾微光)
      vec3 lightDir = normalize(vec3(-0.45, 0.55, 0.72));
      float ndl = max(dot(n, lightDir), 0.0);
      vec3 tint = mix(vec3(0.84, 0.90, 0.96), vec3(1.06, 1.05, 1.02), ndl);
      col *= tint;
      col = mix(col, vec3(0.85, 0.88, 0.87), (1.0 - vDepth) * 0.16);
    } else if (uLightingMode == 2) {
      // Sunlit Qinglv (日照青绿 — warm grazing gold light along ridges)
      float angle = uTime * 0.25;
      vec3 lightDir = normalize(vec3(0.65 * cos(angle), 0.52, 0.60));
      float ndl = max(dot(n, lightDir), 0.0);
      float rim = pow(1.0 - max(n.z, 0.0), 2.2) * 0.26;
      col *= mix(vec3(0.88, 0.85, 0.82), vec3(1.16, 1.09, 0.95), ndl);
      col += vec3(0.95, 0.78, 0.42) * rim * (0.4 + 0.6 * vDepth);
    } else if (uLightingMode == 3) {
      // Dusk Glow (暮色苍茫)
      vec3 lightDir = normalize(vec3(0.75, 0.22, 0.52));
      float ndl = max(dot(n, lightDir), 0.0);
      col *= mix(vec3(0.62, 0.66, 0.78), vec3(1.15, 0.88, 0.66), ndl);
    }
  }

  // ---- Aerial Perspective (远山空气透视) ----
  if (uEnableAerial > 0.5 && uViewMode == 0) {
    float farness = pow(clamp(1.0 - vDepth, 0.0, 1.0), 1.65);
    vec3 mistTint = vec3(0.89, 0.86, 0.79);
    col = mix(col, mistTint, farness * 0.24);
  }

  // ---- Exploded View: Occlusion Hole -> LaMa Ink Growth Reveal ----
  if (uIsBaseline < 0.5 && synth > 0.06 && uInpaintReveal < 0.995 && uViewMode == 0) {
    float nInk = noise2(vUv * 18.0) * 0.26 + noise2(vUv * 42.0) * 0.14;
    float edgeDist = clamp(synth + nInk - 0.18, 0.0, 1.0);
    float grown = smoothstep(edgeDist - 0.08, edgeDist + 0.08, uInpaintReveal * 1.18);
    // Dark paper-void hole with subtle cinnabar/gold ink-growth frontier
    vec3 holeCol = vec3(0.08, 0.09, 0.10);
    float frontier = smoothstep(0.02, 0.22, grown) * (1.0 - smoothstep(0.55, 0.95, grown));
    vec3 frontierGlow = vec3(0.85, 0.56, 0.28) * frontier * 0.75;
    col = mix(holeCol, col, grown) + frontierGlow;
  }

  // ---- View Mode Overrides ----
  if (uViewMode == 2) {
    // 水墨灰度深度图
    col = texture2D(uDepthInkTex, vUv).rgb;
  } else if (uViewMode == 3) {
    // 伪彩深度图
    col = texture2D(uDepthColorTex, vUv).rgb;
  } else if (uViewMode == 4) {
    // 补全区域高亮视图 (Cinnabar/Gold glow over synthesized occluded regions)
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    vec3 muted = mix(vec3(luma * 0.85), col, 0.35);
    vec3 highlight = mix(vec3(0.86, 0.32, 0.24), vec3(0.95, 0.72, 0.30), smoothstep(0.35, 0.85, synth));
    col = mix(muted, highlight, smoothstep(0.08, 0.55, synth) * 0.88);
  }

  // ---- Topographic Depth Contour Scan Wave (深度等高线扫描波) ----
  if (uContourPulse > -0.15 && uContourPulse < 1.25) {
    float waveDist = abs(vDepth - uContourPulse);
    float band = exp(-pow(waveDist / 0.11, 2.0));
    float contourLines = abs(fract(vDepth * 22.0) - 0.5);
    float lineMask = 1.0 - smoothstep(0.015, 0.065, contourLines);
    vec3 goldCyan = mix(vec3(0.45, 0.82, 0.76), vec3(0.96, 0.80, 0.45), vDepth);
    col += goldCyan * band * (0.14 + 0.72 * lineMask);
  }

  // ---- Ink-Wash Wipe Transition Effect ----
  if (uInkWipe < 0.999) {
    float nWipe = noise2(vec2(screenX, screenY) * 14.0) * 0.12;
    float frontier = screenX + nWipe;
    float edge = smoothstep(uInkWipe - 0.06, uInkWipe + 0.01, frontier);
    float ring = exp(-pow((frontier - uInkWipe) / 0.025, 2.0));
    col = mix(col, vec3(0.11, 0.12, 0.13), edge * 0.45);
    col += vec3(0.86, 0.78, 0.62) * ring * 0.32;
  }

  gl_FragColor = vec4(col, alpha);
}
`;

export const MIST_VERTEX_SHADER = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const MIST_FRAGMENT_SHADER = /* glsl */ `
precision mediump float;

uniform float uTime;
uniform float uOpacity;
uniform float uSeed;
uniform vec3 uColor;

varying vec2 vUv;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p *= 2.04;
    a *= 0.5;
  }
  return v;
}

void main() {
  vec2 flow = vec2(vUv.x * 2.8 - uTime * (0.022 + uSeed * 0.008), vUv.y * 2.2 + uSeed * 3.1);
  float n1 = fbm(flow);
  float n2 = fbm(flow * 1.7 + vec2(uTime * 0.012, -uTime * 0.008));
  float mist = smoothstep(0.38, 0.82, n1 * 0.65 + n2 * 0.35);

  // Soft vignette fade so mist floats organically inside mountain valleys
  float horizFade = smoothstep(0.0, 0.22, vUv.x) * smoothstep(1.0, 0.78, vUv.x);
  float vertFade = smoothstep(0.06, 0.35, vUv.y) * smoothstep(0.95, 0.42, vUv.y);
  float a = mist * horizFade * vertFade * uOpacity;
  if (a < 0.004) discard;
  gl_FragColor = vec4(uColor, a);
}
`;

export const DOF_VERTEX_SHADER = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

export const DOF_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform vec2 uTexelSize;
uniform float uFocusDepth;   // 0..1 linear scene focus
uniform float uAperture;     // blur strength 0..1
uniform float uCameraNear;
uniform float uCameraFar;

varying vec2 vUv;

float linearizeDepth(float z) {
  float ndc = z * 2.0 - 1.0;
  return (2.0 * uCameraNear * uCameraFar) / (uCameraFar + uCameraNear - ndc * (uCameraFar - uCameraNear));
}

void main() {
  vec4 center = texture2D(uColorTex, vUv);
  if (uAperture <= 0.001) {
    gl_FragColor = center;
    return;
  }

  float rawD = texture2D(uDepthTex, vUv).r;
  float linD = linearizeDepth(rawD);
  // Normalize focal plane around typical camera viewing distance [1.0..5.5]
  float normD = clamp((linD - 0.8) / 4.2, 0.0, 1.0);
  float coc = abs(normD - uFocusDepth) * uAperture * 9.5;
  coc = clamp(coc, 0.0, 6.5);

  if (coc < 0.25) {
    gl_FragColor = center;
    return;
  }

  vec3 acc = center.rgb;
  float wSum = 1.0;
  // 12-tap golden-angle bokeh disk
  const float GOLDEN = 2.39996323;
  for (int i = 1; i <= 12; i++) {
    float fi = float(i);
    float r = sqrt(fi / 12.0) * coc;
    float ang = fi * GOLDEN;
    vec2 offset = vec2(cos(ang), sin(ang)) * r * uTexelSize;
    vec3 s = texture2D(uColorTex, clamp(vUv + offset, 0.001, 0.999)).rgb;
    acc += s;
    wSum += 1.0;
  }

  gl_FragColor = vec4(acc / wSum, center.a);
}
`;
