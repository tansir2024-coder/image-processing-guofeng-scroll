/**
 * Custom GLSL shaders for Guofeng Scroll 3D v3:
 *  - Live 3-Method Depth Switching & GPU Multi-Weight Fusion at 165 FPS
 *    (Method 1: ViT PatchFusion | Method 2: Apple Depth Pro | Method 3: SAM Semantic | Live Fusion)
 *  - Decoupled Normal (64px dilated) vs Exploded (crisp silhouette + gold rim) Alpha
 *  - Zero-overlap midpoint zone clipping, streamed UHD detail, water ripples, relighting, DOF
 */

export const LAYER_VERTEX_SHADER = /* glsl */ `
uniform sampler2D uDepthTex;
uniform sampler2D uComposedDepthTex;
uniform sampler2D uDepthM1Tex;
uniform sampler2D uDepthM2Tex;
uniform sampler2D uDepthM3Tex;
uniform sampler2D uDepthM4Tex;
uniform int uDepthSource;      // 0=ComposedActive, 1=M1_ViT, 2=M2_DepthPro, 3=M3_SAM, 4=M4_DomainBridge, 5=Live4WeightGPU
uniform float uUseComposed3D;  // 1.0 when previewing newly stacked depth before 5-layer re-bake
uniform vec4 uFusionWeights;   // (w1, w2, w3, w4)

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

float evalDepth(vec2 uv) {
  if (uDepthSource == 0) {
    return (uIsBaseline > 0.5 || uUseComposed3D > 0.5)
      ? texture2D(uComposedDepthTex, uv).r
      : texture2D(uDepthTex, uv).r;
  }
  if (uDepthSource == 1) return texture2D(uDepthM1Tex, uv).r;
  if (uDepthSource == 2) return texture2D(uDepthM2Tex, uv).r;
  if (uDepthSource == 3) return texture2D(uDepthM3Tex, uv).r;
  if (uDepthSource == 4) return texture2D(uDepthM4Tex, uv).r;
  float d1 = texture2D(uDepthM1Tex, uv).r;
  float d2 = texture2D(uDepthM2Tex, uv).r;
  float d3 = texture2D(uDepthM3Tex, uv).r;
  float d4 = texture2D(uDepthM4Tex, uv).r;
  float ws = max(uFusionWeights.x + uFusionWeights.y + uFusionWeights.z + uFusionWeights.w, 1e-4);
  return (uFusionWeights.x * d1 + uFusionWeights.y * d2 + uFusionWeights.z * d3 + uFusionWeights.w * d4) / ws;
}

void main() {
  vUv = uv;
  float d = evalDepth(uv);
  vDepth = d;

  float reliefZ = (d - 0.5) * uDepthScale * uReliefProgress;
  float centeredLayer = uLayerIndex - (uTotalLayers - 1.0) * 0.5;
  float explodeZ = (uIsBaseline > 0.5) ? 0.0 : (centeredLayer * uExplodeOffset);

  vec3 displaced = position;
  displaced.z += reliefZ + explodeZ;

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
uniform sampler2D uComposedDepthTex;
uniform sampler2D uDepthM1Tex;
uniform sampler2D uDepthM2Tex;
uniform sampler2D uDepthM3Tex;
uniform sampler2D uDepthM4Tex;
uniform sampler2D uClpdSemTex;
uniform sampler2D uNormalTex;
uniform sampler2D uWaterMaskTex;
uniform sampler2D uSynthMaskTex;

uniform int uDepthSource;      // 0=ComposedActive, 1=M1_ViT, 2=M2_DepthPro, 3=M3_SAM, 4=M4_DomainBridge, 5=Live4WeightGPU
uniform float uUseComposed3D;
uniform vec4 uFusionWeights;

uniform vec4 uZoneFade;
uniform float uTime;
uniform float uExplodeOffset;
uniform int uViewMode;         // 0=3D, 1=Original, 2=InkDepth, 3=ColorDepth, 4=SynthHighlight, 5=CLPD_Semantic
uniform float uIsBaseline;
uniform float uIsBackground;
uniform float uEnableSrBoost;
uniform float uUhdLoaded;
uniform float uZoomBoost;
uniform float uInpaintReveal;
uniform float uEnableWater;
uniform float uEnableAerial;
uniform int uLightingMode;
uniform float uContourPulse;
uniform float uInkWipe;
uniform float uEnableSplit;
uniform float uSplitX;
uniform float uClipSide;

varying vec2 vUv;
varying float vDepth;
varying float vWorldZ;
varying vec4 vClipPos;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float evalLiveDepth(vec2 uv) {
  if (uDepthSource == 0) {
    return (uIsBaseline > 0.5 || uUseComposed3D > 0.5 || uViewMode == 2 || uViewMode == 3)
      ? texture2D(uComposedDepthTex, uv).r
      : texture2D(uDepthTex, uv).r;
  }
  if (uDepthSource == 1) return texture2D(uDepthM1Tex, uv).r;
  if (uDepthSource == 2) return texture2D(uDepthM2Tex, uv).r;
  if (uDepthSource == 3) return texture2D(uDepthM3Tex, uv).r;
  if (uDepthSource == 4) return texture2D(uDepthM4Tex, uv).r;
  float d1 = texture2D(uDepthM1Tex, uv).r;
  float d2 = texture2D(uDepthM2Tex, uv).r;
  float d3 = texture2D(uDepthM3Tex, uv).r;
  float d4 = texture2D(uDepthM4Tex, uv).r;
  float ws = max(uFusionWeights.x + uFusionWeights.y + uFusionWeights.z + uFusionWeights.w, 1e-4);
  return (uFusionWeights.x * d1 + uFusionWeights.y * d2 + uFusionWeights.z * d3 + uFusionWeights.w * d4) / ws;
}

// Analytical Turbo colormap for real-time GPU depth method comparison & live fusion
vec3 turboColormap(float x) {
  x = clamp(x, 0.0, 1.0);
  const vec4 kRed = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  const vec4 kGreen = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  const vec4 kBlue = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  const vec2 kRed2 = vec2(-152.94239396, 59.28637943);
  const vec2 kGreen2 = vec2(4.27729857, 2.82956604);
  const vec2 kBlue2 = vec2(-89.90310912, 27.34824973);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(
    dot(v4, kRed) + dot(v2, kRed2),
    dot(v4, kGreen) + dot(v2, kGreen2),
    dot(v4, kBlue) + dot(v2, kBlue2)
  ), 0.0, 1.0);
}

// Analytical Xuan-paper ink-wash depth palette
vec3 inkDepthColor(float d) {
  vec3 paper = vec3(0.925, 0.894, 0.827);
  vec3 ink = vec3(0.102, 0.122, 0.141);
  return mix(paper, ink, pow(clamp(d, 0.0, 1.0), 0.92));
}

void main() {
  vec2 ndc = vClipPos.xy / max(vClipPos.w, 1e-5);
  float screenX = ndc.x * 0.5 + 0.5;
  float screenY = ndc.y * 0.5 + 0.5;

  if (uEnableSplit > 0.5) {
    if (uClipSide < -0.5 && screenX > uSplitX) discard;
    if (uClipSide > 0.5 && screenX < uSplitX) discard;
  }

  vec4 baseSample = texture2D(uColorTex, vUv);
  vec3 maskInfo = texture2D(uSynthMaskTex, vUv).rgb;
  float synth = maskInfo.r;
  float crispVis = maskInfo.g;
  float silRim = maskInfo.b;

  float alpha = (uIsBackground > 0.5) ? 1.0 : baseSample.a;

  // Decoupled Exploded-View crisp silhouette
  float explodeT = smoothstep(0.01, 0.12, uExplodeOffset);
  if (uIsBackground < 0.5 && uIsBaseline < 0.5 && explodeT > 0.001) {
    float sharpVis = smoothstep(0.18, 0.66, crispVis);
    alpha = mix(alpha, sharpVis, explodeT);
  }

  // Seamless midpoint clip across partitioned scroll zones (0.0015 subpixel guard prevents 1px hairline gaps)
  if (uZoneFade.x > 0.001 && vUv.x < uZoneFade.x * 0.5 - 0.0015) discard;
  if (uZoneFade.y > 0.001 && vUv.x > 1.0 - uZoneFade.y * 0.5 + 0.0015) discard;
  if (uZoneFade.z > 0.001 && (1.0 - vUv.y) < uZoneFade.z * 0.5 - 0.0015) discard;
  if (uZoneFade.w > 0.001 && vUv.y < uZoneFade.w * 0.5 - 0.0015) discard;

  if (alpha < 0.015) discard;

  vec3 col = baseSample.rgb;
  float liveD = evalLiveDepth(vUv);

  // ---- Dynamic Zoom Detail Enhancement ----
  if (uEnableSrBoost > 0.5 && uUhdLoaded > 0.01 && uViewMode == 0) {
    float detailStrength = clamp(0.28 + 0.72 * uZoomBoost, 0.0, 1.0) * uUhdLoaded;
    vec3 srCol = texture2D(uSrTex, vUv).rgb;
    vec3 hf = (texture2D(uDetailHfTex, vUv).rgb - 0.5) * 1.15;
    float paper = (texture2D(uPaperGrainTex, vUv * 6.0).r - 0.5) * 0.055;
    float visWeight = 1.0 - smoothstep(0.12, 0.58, synth);
    vec3 enhanced = mix(col, srCol, detailStrength * 0.88 * visWeight);
    enhanced += hf * (uZoomBoost * 0.28 * uUhdLoaded);
    enhanced += vec3(paper, paper * 0.96, paper * 0.88) * (uZoomBoost * 0.8);
    col = clamp(enhanced, 0.0, 1.0);
  }

  // ---- Water Micro-Ripple Shimmer ----
  if (uEnableWater > 0.5 && uViewMode == 0) {
    float water = texture2D(uWaterMaskTex, vUv).r;
    if (water > 0.05) {
      float wave1 = sin(vUv.y * 150.0 + uTime * 2.0 + sin(vUv.x * 34.0 + uTime * 0.65) * 2.0);
      float wave2 = sin(vUv.y * 88.0 - uTime * 1.35 + vUv.x * 48.0);
      float shimmer = (wave1 * 0.55 + wave2 * 0.45);
      vec2 rippleUv = vUv + vec2(shimmer * 0.0012 * water, 0.0);
      vec3 rippleCol = texture2D(uColorTex, clamp(rippleUv, 0.001, 0.999)).rgb;
      col = mix(col, rippleCol, water * 0.48);
      float gleam = smoothstep(0.65, 0.98, shimmer) * water * 0.07;
      col += vec3(gleam * 0.96, gleam * 0.98, gleam * 0.86);
    }
  }

  // ---- Normal-Mapped Museum Relighting ----
  if (uViewMode == 0 && uLightingMode > 0) {
    vec3 n = normalize(texture2D(uNormalTex, vUv).rgb * 2.0 - 1.0);
    if (uLightingMode == 1) {
      vec3 lightDir = normalize(vec3(-0.45, 0.55, 0.72));
      float ndl = max(dot(n, lightDir), 0.0);
      col *= mix(vec3(0.86, 0.91, 0.96), vec3(1.06, 1.05, 1.01), ndl);
      col = mix(col, vec3(0.84, 0.86, 0.82), (1.0 - liveD) * 0.14);
    } else if (uLightingMode == 2) {
      float angle = uTime * 0.24;
      vec3 lightDir = normalize(vec3(0.65 * cos(angle), 0.52, 0.60));
      float ndl = max(dot(n, lightDir), 0.0);
      float rim = pow(1.0 - max(n.z, 0.0), 2.3) * 0.24;
      col *= mix(vec3(0.89, 0.86, 0.82), vec3(1.15, 1.09, 0.96), ndl);
      col += vec3(0.95, 0.78, 0.42) * rim * (0.4 + 0.6 * liveD);
    } else if (uLightingMode == 3) {
      vec3 lightDir = normalize(vec3(0.75, 0.22, 0.52));
      float ndl = max(dot(n, lightDir), 0.0);
      col *= mix(vec3(0.64, 0.68, 0.79), vec3(1.14, 0.89, 0.68), ndl);
    }
  }

  // ---- Subtle Aerial Perspective ----
  if (uEnableAerial > 0.5 && uViewMode == 0) {
    float farness = pow(clamp(1.0 - liveD, 0.0, 1.0), 1.8);
    col = mix(col, vec3(0.82, 0.77, 0.66), farness * 0.16);
  }

  // ---- Exploded View: Occlusion Hole -> LaMa Ink Growth Reveal ----
  if (uIsBaseline < 0.5 && synth > 0.06 && uInpaintReveal < 0.995 && uViewMode == 0) {
    float nInk = noise2(vUv * 18.0) * 0.26 + noise2(vUv * 42.0) * 0.14;
    float edgeDist = clamp(synth + nInk - 0.18, 0.0, 1.0);
    float grown = smoothstep(edgeDist - 0.08, edgeDist + 0.08, uInpaintReveal * 1.18);
    vec3 holeCol = vec3(0.08, 0.09, 0.10);
    float frontier = smoothstep(0.02, 0.22, grown) * (1.0 - smoothstep(0.55, 0.95, grown));
    col = mix(holeCol, col, grown) + vec3(0.86, 0.58, 0.28) * frontier * 0.72;
  }

  // Subtle museum glass-layer contour rim when exploded
  if (uIsBackground < 0.5 && uIsBaseline < 0.5 && explodeT > 0.05 && uViewMode == 0) {
    col = mix(col, vec3(0.86, 0.76, 0.52), silRim * explodeT * 0.26);
  }

  // ---- View Mode Overrides (Live GPU Depth Colormaps & CLPD 14-Class Semantic Overlay) ----
  if (uViewMode == 2) {
    col = inkDepthColor(liveD);
  } else if (uViewMode == 3) {
    col = turboColormap(liveD);
  } else if (uViewMode == 4) {
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    vec3 muted = mix(vec3(luma * 0.85), col, 0.35);
    vec3 highlight = mix(vec3(0.86, 0.32, 0.24), vec3(0.95, 0.72, 0.30), smoothstep(0.35, 0.85, synth));
    col = mix(muted, highlight, smoothstep(0.08, 0.55, synth) * 0.88);
  } else if (uViewMode == 5) {
    col = texture2D(uClpdSemTex, vUv).rgb;
  }

  // ---- Depth Contour Scan Wave ----
  if (uContourPulse > -0.15 && uContourPulse < 1.25) {
    float waveDist = abs(liveD - uContourPulse);
    float band = exp(-pow(waveDist / 0.11, 2.0));
    float contourLines = abs(fract(liveD * 22.0) - 0.5);
    float lineMask = 1.0 - smoothstep(0.015, 0.065, contourLines);
    vec3 goldCyan = mix(vec3(0.45, 0.82, 0.76), vec3(0.96, 0.80, 0.45), liveD);
    col += goldCyan * band * (0.14 + 0.70 * lineMask);
  }

  // ---- Organic Ink-Wash Transition ----
  if (uInkWipe < 0.999) {
    float nWipe = noise2(vec2(screenX, screenY) * 14.0) * 0.12;
    float frontier = screenX + nWipe;
    float edge = smoothstep(uInkWipe - 0.06, uInkWipe + 0.01, frontier);
    float ring = exp(-pow((frontier - uInkWipe) / 0.025, 2.0));
    col = mix(col, vec3(0.11, 0.12, 0.13), edge * 0.42);
    col += vec3(0.86, 0.78, 0.62) * ring * 0.30;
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

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
float noise(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fbm(vec2 p) {
  float v = 0.0; float a = 0.5;
  for (int i = 0; i < 4; i++) { v += a * noise(p); p *= 2.04; a *= 0.5; }
  return v;
}
void main() {
  vec2 flow = vec2(vUv.x * 4.2 - uTime * (0.018 + uSeed * 0.006), vUv.y * 2.4 + uSeed * 3.1);
  float mist = smoothstep(0.42, 0.84, fbm(flow) * 0.65 + fbm(flow * 1.7 + vec2(uTime * 0.010, -uTime * 0.007)) * 0.35);
  float horizFade = smoothstep(0.0, 0.14, vUv.x) * smoothstep(1.0, 0.86, vUv.x);
  float vertFade = smoothstep(0.08, 0.36, vUv.y) * smoothstep(0.94, 0.42, vUv.y);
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
uniform float uFocusDepth;
uniform float uAperture;
uniform float uCameraNear;
uniform float uCameraFar;
varying vec2 vUv;

float linearizeDepth(float z) {
  float ndc = z * 2.0 - 1.0;
  return (2.0 * uCameraNear * uCameraFar) / (uCameraFar + uCameraNear - ndc * (uCameraFar - uCameraNear));
}
void main() {
  vec4 center = texture2D(uColorTex, vUv);
  if (uAperture <= 0.001) { gl_FragColor = center; return; }
  float normD = clamp((linearizeDepth(texture2D(uDepthTex, vUv).r) - 0.8) / 4.2, 0.0, 1.0);
  float coc = clamp(abs(normD - uFocusDepth) * uAperture * 8.5, 0.0, 6.0);
  if (coc < 0.25) { gl_FragColor = center; return; }
  vec3 acc = center.rgb; float wSum = 1.0;
  const float GOLDEN = 2.39996323;
  for (int i = 1; i <= 12; i++) {
    float fi = float(i);
    float r = sqrt(fi / 12.0) * coc;
    float ang = fi * GOLDEN;
    acc += texture2D(uColorTex, clamp(vUv + vec2(cos(ang), sin(ang)) * r * uTexelSize, 0.001, 0.999)).rgb;
    wSum += 1.0;
  }
  gl_FragColor = vec4(acc / wSum, center.a);
}
`;
