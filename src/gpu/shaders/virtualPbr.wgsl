// Pass 1A (Virtual Shadow Map), Pass 1B (Real Proxy Shadow Map),
// Pass 2 (Proxy Depth Pre-Pass + Virtual Cook-Torrance GGX PBR with L2 SH, Cubemap IBL, Dual Shadows)

struct CameraUniform {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  cameraPosNear: vec4<f32>,
  viewportFar: vec4<f32>,
  focalCounts: vec4<f32>,
  flagsTime: vec4<f32>,
};

struct LightingUniform {
  lightViewProj: mat4x4<f32>,
  sh: array<vec4<f32>, 9>,
  keyDirEnabled: vec4<f32>,
  keyColorStrength: vec4<f32>,
  ambientShadowBias: vec4<f32>,
  probePosRadius: vec4<f32>,
  shadowParams: vec4<f32>,
};

struct ObjectUniform {
  model: mat4x4<f32>,
  baseColorMetallic: vec4<f32>,
  emissiveRoughness: vec4<f32>,
};

struct ProxyUniform {
  offset: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light: LightingUniform;
@group(0) @binding(2) var virtualShadowTex: texture_depth_2d;
@group(0) @binding(3) var realShadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(0) @binding(5) var envCubeTex: texture_cube<f32>;
@group(0) @binding(6) var envSampler: sampler;

@group(1) @binding(0) var<uniform> obj: ObjectUniform;

struct VsIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct VsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

const PI: f32 = 3.14159265359;
const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_4: f32 = 0.5462742152960396;

fn evalShIrradiance(n: vec3<f32>) -> vec3<f32> {
  let x = n.x;
  let y = n.y;
  let z = n.z;
  var irr = light.sh[0].xyz * SH_C0;
  irr += light.sh[1].xyz * (SH_C1 * y);
  irr += light.sh[2].xyz * (SH_C1 * z);
  irr += light.sh[3].xyz * (SH_C1 * x);
  irr += light.sh[4].xyz * (SH_C2_0 * x * y);
  irr += light.sh[5].xyz * (SH_C2_0 * y * z);
  irr += light.sh[6].xyz * (SH_C2_2 * (3.0 * z * z - 1.0));
  irr += light.sh[7].xyz * (SH_C2_0 * x * z);
  irr += light.sh[8].xyz * (SH_C2_4 * (x * x - y * y));
  return max(irr, vec3<f32>(0.02));
}

fn distributionGGX(nDotH: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 1e-5);
}

fn geometrySchlickGGX(nDotV: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) / 8.0;
  return nDotV / max(nDotV * (1.0 - k) + k, 1e-5);
}

fn geometrySmith(nDotV: f32, nDotL: f32, roughness: f32) -> f32 {
  return geometrySchlickGGX(nDotV, roughness) * geometrySchlickGGX(nDotL, roughness);
}

fn fresnelSchlickRoughness(cosTheta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
  return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn sampleShadowPcf(tex: texture_depth_2d, texSize: f32, worldPos: vec3<f32>, normal: vec3<f32>, bias: f32) -> f32 {
  let offsetPos = worldPos + normal * 0.008;
  let lc = light.lightViewProj * vec4<f32>(offsetPos, 1.0);
  let ndc = lc.xyz / lc.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
    return 1.0;
  }
  let texel = 1.0 / texSize;
  let depthRef = clamp(ndc.z - bias, 0.0, 1.0);
  var sum: f32 = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      sum += textureSampleCompareLevel(tex, shadowSampler, uv + vec2<f32>(f32(dx), f32(dy)) * texel, depthRef);
    }
  }
  return sum / 9.0;
}

@vertex
fn vsShadowVirtual(in: VsIn) -> @builtin(position) vec4<f32> {
  let wp = obj.model * vec4<f32>(in.position, 1.0);
  return light.lightViewProj * wp;
}

@vertex
fn vsMain(in: VsIn) -> VsOut {
  let wp = (obj.model * vec4<f32>(in.position, 1.0)).xyz;
  let normalMat = mat3x3<f32>(obj.model[0].xyz, obj.model[1].xyz, obj.model[2].xyz);
  var out: VsOut;
  out.position = cam.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = normalize(normalMat * in.normal);
  out.uv = in.uv;
  return out;
}

@fragment
fn fsPbr(in: VsOut) -> @location(0) vec4<f32> {
  let N = normalize(in.worldNormal);
  let V = normalize(cam.cameraPosNear.xyz - in.worldPos);
  let L = normalize(light.keyDirEnabled.xyz);
  let H = normalize(V + L);

  let albedo = obj.baseColorMetallic.rgb;
  let metallic = clamp(obj.baseColorMetallic.a, 0.0, 1.0);
  let roughness = clamp(obj.emissiveRoughness.a, 0.04, 1.0);
  let emissive = obj.emissiveRoughness.rgb;
  let lightingOn = light.keyDirEnabled.w > 0.5;

  let nDotV = max(dot(N, V), 0.001);
  let nDotL = max(dot(N, L), 0.0);
  let nDotH = max(dot(N, H), 0.0);
  let hDotV = max(dot(H, V), 0.0);

  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let F = fresnelSchlickRoughness(hDotV, f0, roughness);
  let D = distributionGGX(nDotH, roughness);
  let G = geometrySmith(nDotV, nDotL, roughness);

  let specDirect = (D * G * F) / max(4.0 * nDotV * nDotL, 1e-4);
  let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);

  // Bidirectional shadow: virtual self-shadow (Pass 1A) * real proxy shadow (Pass 1B)
  let shadowV = sampleShadowPcf(virtualShadowTex, light.shadowParams.x, in.worldPos, N, light.ambientShadowBias.w);
  let shadowR = select(
    1.0,
    sampleShadowPcf(realShadowTex, 512.0, in.worldPos, N, light.ambientShadowBias.w * 2.2),
    light.shadowParams.y > 0.5,
  );
  let visibility = min(shadowV, shadowR);

  let keyRadiance = light.keyColorStrength.rgb;
  let directLo = (kD * albedo / PI + specDirect) * keyRadiance * nDotL * visibility;

  // Diffuse IBL from estimated L2 SH (or neutral ambient when toggled off)
  var diffuseIbl: vec3<f32>;
  var specIbl: vec3<f32>;
  let R = reflect(-V, N);
  let envColor = textureSampleLevel(envCubeTex, envSampler, R, 0.0).rgb;
  let shIrr = evalShIrradiance(N);
  let fIbl = fresnelSchlickRoughness(nDotV, f0, roughness);
  let kDIbl = (vec3<f32>(1.0) - fIbl) * (1.0 - metallic);

  if (lightingOn) {
    diffuseIbl = kDIbl * albedo * shIrr;
    // Blend sharp cubemap reflection with smooth SH reflection according to roughness
    let roughEnv = mix(envColor, evalShIrradiance(R), roughness * roughness);
    // Modulate metallic reflection subtly with real-to-virtual shadow occlusion
    let aoVis = mix(0.42, 1.0, shadowR);
    specIbl = roughEnv * fIbl * (1.0 - roughness * 0.45) * aoVis;
  } else {
    diffuseIbl = kDIbl * albedo * vec3<f32>(0.38, 0.38, 0.40);
    specIbl = vec3<f32>(0.25) * fIbl * (1.0 - roughness * 0.5);
  }

  let color = directLo + diffuseIbl + specIbl + emissive;
  // Alpha = 1.0 marks valid virtual PBR pixels for Pass 5 hybrid composite
  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}

// Proxy Mesh depth-only entry points reuse cam (@group(0) @binding(0)),
// light (@group(0) @binding(1)), and obj.model (@group(1) @binding(0)) for translation offset.
@vertex
fn vsProxyShadow(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  let wp = obj.model * vec4<f32>(pos, 1.0);
  return light.lightViewProj * wp;
}

@vertex
fn vsProxyDepth(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  let wp = obj.model * vec4<f32>(pos, 1.0);
  return cam.viewProj * wp;
}
