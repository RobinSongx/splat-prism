// Pass 5: Full-screen Hybrid Composite + Depth-Reconstructed 3DGS Shadow Catcher + 7 Debug Views + ACES

struct CameraUniform {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  cameraPosNear: vec4<f32>,
  viewportFar: vec4<f32>,
  focalCounts: vec4<f32>,
  flagsTime: vec4<f32>,
}

struct LightingUniform {
  lightViewProj: mat4x4<f32>,
  sh: array<vec4<f32>, 9>,
  keyDirEnabled: vec4<f32>,
  keyColorStrength: vec4<f32>,
  ambientShadowBias: vec4<f32>,
  probePosRadius: vec4<f32>,
  shadowParams: vec4<f32>,
}

struct SliceUniform {
  planeOriginMode: vec4<f32>,
  planeNormalEdge: vec4<f32>,
  boxMin: vec4<f32>,
  boxMax: vec4<f32>,
  edgeColor: vec4<f32>,
  extra: vec4<u32>,
}

struct SemanticClassGpu {
  info: vec4<u32>,
  tint: vec4<f32>,
  offset: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light: LightingUniform;
@group(0) @binding(2) var<uniform> slice: SliceUniform;
@group(0) @binding(3) var<storage, read> semStates: array<SemanticClassGpu>;

@group(1) @binding(0) var splatColorTex: texture_2d<f32>;
@group(1) @binding(1) var splatDepthAccumTex: texture_2d<f32>;
@group(1) @binding(2) var overdrawTex: texture_2d<f32>;
@group(1) @binding(3) var virtualColorTex: texture_2d<f32>;
@group(1) @binding(4) var virtualDepthTex: texture_depth_2d;
@group(1) @binding(5) var splatCoreDepthTex: texture_depth_2d;
@group(1) @binding(6) var semanticIdTex: texture_2d<u32>;
@group(1) @binding(7) var virtualShadowTex: texture_depth_2d;
@group(1) @binding(8) var shadowSampler: sampler_comparison;
@group(1) @binding(9) var envCubeTex: texture_cube<f32>;
@group(1) @binding(10) var envSampler: sampler;

struct VsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vsFullScreen(@builtin(vertex_index) vid: u32) -> VsOut {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  let p = pos[vid];
  var out: VsOut;
  out.position = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn acesToneMap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Photo-faithful shoulder rolloff for real-world sRGB 3DGS scans:
// preserves exact [0, 0.85] photographic contrast while smoothly rolling off >1.0 HDR PBR highlights.
fn photoToneMap(x: vec3<f32>) -> vec3<f32> {
  let c = max(x, vec3<f32>(0.0));
  let knee = vec3<f32>(0.85);
  let over = max(c - knee, vec3<f32>(0.0));
  let rolled = knee + (vec3<f32>(0.15) * over) / (over + vec3<f32>(0.15));
  return clamp(select(c, rolled, c > knee), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn toneMapScene(x: vec3<f32>, isSrgbScene: bool) -> vec3<f32> {
  if (isSrgbScene) {
    return photoToneMap(x);
  }
  return acesToneMap(x);
}

fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

// Smooth Turbo colormap for depth and overdraw diagnostics
fn turboColormap(xIn: f32) -> vec3<f32> {
  let x = clamp(xIn, 0.0, 1.0);
  let kRed = vec4<f32>(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  let kGreen = vec4<f32>(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  let kBlue = vec4<f32>(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  let kRed2 = vec2<f32>(-152.94239396, 59.28637943);
  let kGreen2 = vec2<f32>(4.27729857, 2.82956604);
  let kBlue2 = vec2<f32>(-89.90310912, 27.34824973);
  let v4 = vec4<f32>(1.0, x, x * x, x * x * x);
  let v2 = v4.zw * v4.z;
  return clamp(vec3<f32>(
    dot(v4, kRed) + dot(v2, kRed2),
    dot(v4, kGreen) + dot(v2, kGreen2),
    dot(v4, kBlue) + dot(v2, kBlue2),
  ), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn reconstructWorldPosFromViewZ(uv: vec2<f32>, viewZ: f32) -> vec3<f32> {
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let pNearClip = cam.invViewProj * vec4<f32>(ndc, 0.0, 1.0);
  let pFarClip = cam.invViewProj * vec4<f32>(ndc, 1.0, 1.0);
  let pNear = pNearClip.xyz / pNearClip.w;
  let pFar = pFarClip.xyz / pFarClip.w;
  let rayDir = normalize(pFar - pNear);
  // Camera forward vector in world space is -viewRow2 = -vec3(view[0].z, view[1].z, view[2].z)
  let camFwd = normalize(vec3<f32>(-cam.view[0].z, -cam.view[1].z, -cam.view[2].z));
  let cosTheta = max(dot(rayDir, camFwd), 1e-4);
  return cam.cameraPosNear.xyz + rayDir * (viewZ / cosTheta);
}

fn sampleVirtualShadowOnSplat(worldPos: vec3<f32>) -> f32 {
  let lc = light.lightViewProj * vec4<f32>(worldPos, 1.0);
  let ndc = lc.xyz / lc.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let texel = 1.0 / light.shadowParams.x;
  let depthRef = clamp(ndc.z - light.ambientShadowBias.w * 1.6, 0.0, 1.0);
  var sum: f32 = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      sum += textureSampleCompareLevel(
        virtualShadowTex,
        shadowSampler,
        uv + vec2<f32>(f32(dx), f32(dy)) * texel,
        depthRef,
      );
    }
  }
  return sum / 9.0;
}

fn studioBackdrop(uv: vec2<f32>) -> vec3<f32> {
  let d = length(uv - vec2<f32>(0.5, 0.48));
  let topCol = vec3<f32>(0.055, 0.068, 0.095);
  let botCol = vec3<f32>(0.025, 0.030, 0.044);
  return mix(topCol, botCol, clamp(uv.y * 0.85 + d * 0.45, 0.0, 1.0));
}

fn sampleCubemapStrip(uv: vec2<f32>) -> vec4<f32> {
  // Bottom-center unobstructed 6-face cubemap preview strip for Lighting Probe debug mode
  let x0 = 0.27;
  let x1 = 0.72;
  let y0 = 0.82;
  let y1 = 0.93;
  if (uv.x < x0 || uv.x > x1 || uv.y < y0 || uv.y > y1) {
    return vec4<f32>(0.0);
  }
  let lx = (uv.x - x0) / (x1 - x0);
  let ly = (uv.y - y0) / (y1 - y0);
  let faceIdx = min(5u, u32(lx * 6.0));
  let fu = fract(lx * 6.0) * 2.0 - 1.0;
  let fv = ly * 2.0 - 1.0;

  var dir: vec3<f32>;
  switch (faceIdx) {
    case 0u: { dir = normalize(vec3<f32>( 1.0, -fv, -fu)); }
    case 1u: { dir = normalize(vec3<f32>(-1.0, -fv,  fu)); }
    case 2u: { dir = normalize(vec3<f32>( fu,  1.0,  fv)); }
    case 3u: { dir = normalize(vec3<f32>( fu, -1.0, -fv)); }
    case 4u: { dir = normalize(vec3<f32>( fu, -fv,  1.0)); }
    default: { dir = normalize(vec3<f32>(-fu, -fv, -1.0)); }
  }
  let c = textureSampleLevel(envCubeTex, envSampler, dir, 0.0).rgb;
  // Crisp thin divider border between faces
  let border = select(0.0, 1.0, abs(fu) > 0.95 || abs(fv) > 0.94);
  let outCol = mix(acesToneMap(c), vec3<f32>(0.25, 0.78, 0.95), border * 0.7);
  return vec4<f32>(outCol, 1.0);
}

@fragment
fn fsComposite(in: VsOut) -> @location(0) vec4<f32> {
  let pix = vec2<i32>(in.position.xy);
  let splatCol = textureLoad(splatColorTex, pix, 0);
  let depthMeta = textureLoad(splatDepthAccumTex, pix, 0);
  let overdraw = textureLoad(overdrawTex, pix, 0).r;
  let virtCol = textureLoad(virtualColorTex, pix, 0);
  let virtDepth = textureLoad(virtualDepthTex, pix, 0);
  let coreDepth = textureLoad(splatCoreDepthTex, pix, 0);
  let rawSemId = textureLoad(semanticIdTex, pix, 0).r;

  let debugMode = u32(cam.flagsTime.y + 0.5);
  let occlusionMode = u32(cam.flagsTime.z + 0.5);
  let depthVisMax = max(0.5, cam.flagsTime.w);
  let isSrgbScene = (u32(cam.focalCounts.w + 0.5) & 2u) != 0u;

  let hasSplat = depthMeta.a > 0.04;
  let expectedViewZ = depthMeta.r / max(depthMeta.a, 1e-4);
  let sliceEdge = clamp(depthMeta.g / max(depthMeta.a, 1e-4), 0.0, 1.0);

  // 1. Apply depth-reconstructed Shadow Catcher on visible 3DGS surface pixels
  var litSplatRgb = splatCol.rgb;
  if (hasSplat) {
    let worldPos = reconstructWorldPosFromViewZ(in.uv, expectedViewZ);
    let shadowVis = sampleVirtualShadowOnSplat(worldPos);
    let shadowStr = select(0.42, light.keyColorStrength.w, light.keyDirEnabled.w > 0.5);
    // Ambient-tinted shadow attenuation (preserves cool fill under warm key light)
    let ambNorm = normalize(max(light.ambientShadowBias.rgb, vec3<f32>(0.05))) * 0.57735;
    let shadowTint = mix(vec3<f32>(1.0 - shadowStr), vec3<f32>(1.0 - shadowStr * 0.85) * (0.75 + 0.45 * ambNorm), light.keyDirEnabled.w);
    let atten = mix(shadowTint, vec3<f32>(1.0), shadowVis);
    litSplatRgb = litSplatRgb * atten;

    // Luminous holographic scanline along spatial slice boundary
    if (sliceEdge > 0.02) {
      let pulse = 0.78 + 0.22 * sin(cam.flagsTime.x * 4.5 + in.uv.y * 55.0);
      litSplatRgb += slice.edgeColor.rgb * (sliceEdge * sliceEdge * 1.85 * pulse) * splatCol.a;
    }
  }

  let bg = studioBackdrop(in.uv);
  var mrFinal: vec3<f32>;
  if (occlusionMode == 0u) {
    // 3DGS Exact Depth Occlusion: splatCol holds only splats in front of virtualDepthTex
    let behind = select(bg, virtCol.rgb, virtCol.a > 0.5);
    mrFinal = litSplatRgb + (1.0 - clamp(splatCol.a, 0.0, 1.0)) * behind;
  } else {
    // Proxy-Mesh Occlusion (Pass 2 already clipped virtual by proxy depth) OR No-Occlusion
    let realLayer = litSplatRgb + (1.0 - clamp(splatCol.a, 0.0, 1.0)) * bg;
    mrFinal = select(realLayer, virtCol.rgb, virtCol.a > 0.5);
  }

  // 2. Dispatch 7 Debug Visualization Modes
  var finalLinear = mrFinal;

  if (debugMode == 1u) {
    // Mode 1: 3DGS Depth Map (Turbo colormap)
    if (hasSplat) {
      let normZ = clamp((expectedViewZ - cam.cameraPosNear.w) / depthVisMax, 0.0, 1.0);
      let dCol = turboColormap(1.0 - normZ);
      return vec4<f32>(dCol, 1.0);
    }
    return vec4<f32>(0.03, 0.04, 0.06, 1.0);
  }

  if (debugMode == 2u) {
    // Mode 2: Occlusion X-Ray Diagnostic
    var baseCol = acesToneMap(litSplatRgb + (1.0 - clamp(splatCol.a, 0.0, 1.0)) * bg) * 0.65;
    if (virtCol.a > 0.5) {
      let realInFront = coreDepth < virtDepth - 0.0005;
      if (realInFront) {
        // Diagonal cyan/magenta X-Ray stripes showing exact occluded virtual pixels
        let stripe = step(0.45, fract((in.position.x + in.position.y) * 0.075));
        let xray = mix(vec3<f32>(0.05, 0.88, 1.0), vec3<f32>(1.0, 0.20, 0.68), stripe * 0.55);
        baseCol = mix(baseCol, xray, 0.82);
      } else {
        // Visible virtual pixels highlighted with subtle emerald tint
        baseCol = mix(acesToneMap(virtCol.rgb), vec3<f32>(0.18, 0.96, 0.58), 0.25);
      }
    }
    return vec4<f32>(linearToSrgb(baseCol), 1.0);
  }

  if (debugMode == 4u) {
    // Mode 4: Crisp Semantic Mask from Pass 4B r32uint
    if (rawSemId > 0u) {
      let sid = min(rawSemId - 1u, 63u);
      let sem = semStates[sid];
      let baseMask = sem.tint.rgb;
      let isHi = (sem.info.x & 2u) != 0u;
      let shaded = mix(baseMask * 0.82, acesToneMap(litSplatRgb), 0.22) + select(vec3<f32>(0.0), vec3<f32>(0.25), isHi);
      return vec4<f32>(linearToSrgb(shaded), 1.0);
    }
    return vec4<f32>(0.04, 0.05, 0.08, 1.0);
  }

  if (debugMode == 6u) {
    // Mode 6: Overdraw / Splat Density Heatmap (log scale over 0..48 overlapping splats/px)
    let normOverdraw = clamp(log2(1.0 + overdraw) / 5.6, 0.0, 1.0);
    let heat = select(vec3<f32>(0.02, 0.03, 0.05), turboColormap(normOverdraw), overdraw > 0.5);
    return vec4<f32>(heat, 1.0);
  }

  // Modes 0 (MR Final), 3 (Env Collision Mesh + Pass 6 overlay), 5 (Lighting Probe + Pass 6 SH sphere)
  var mapped = toneMapScene(finalLinear, isSrgbScene);
  if (debugMode == 5u) {
    let strip = sampleCubemapStrip(in.uv);
    if (strip.a > 0.5) {
      mapped = strip.rgb;
    }
  }
  return vec4<f32>(linearToSrgb(mapped), 1.0);
}
