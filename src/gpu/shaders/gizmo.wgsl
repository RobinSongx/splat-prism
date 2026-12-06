// Pass 6: 3D R&D Gizmos (Proxy Collision Wireframes, Contact Normals, Key Light Ray,
// Spatial Slice Frame, and 3D L2 SH Irradiance Probe Sphere)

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

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light: LightingUniform;

struct LineVsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vsLine(
  @location(0) pos: vec3<f32>,
  @location(1) col: vec4<f32>,
) -> LineVsOut {
  var out: LineVsOut;
  out.position = cam.viewProj * vec4<f32>(pos, 1.0);
  out.color = col;
  return out;
}

@fragment
fn fsLine(in: LineVsOut) -> @location(0) vec4<f32> {
  return in.color;
}

const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_4: f32 = 0.5462742152960396;

struct ProbeVsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) worldPos: vec3<f32>,
};

@vertex
fn vsProbeSphere(
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
) -> ProbeVsOut {
  let radius = 0.085;
  let wp = light.probePosRadius.xyz + pos * radius;
  var out: ProbeVsOut;
  out.position = cam.viewProj * vec4<f32>(wp, 1.0);
  out.normal = normalize(normal);
  out.worldPos = wp;
  return out;
}

fn evalShIrradiance(n: vec3<f32>) -> vec3<f32> {
  let x = n.x; let y = n.y; let z = n.z;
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

@fragment
fn fsProbeSphere(in: ProbeVsOut) -> @location(0) vec4<f32> {
  let N = normalize(in.normal);
  let V = normalize(cam.cameraPosNear.xyz - in.worldPos);
  let irr = evalShIrradiance(N) * 1.25;
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  let col = irr + vec3<f32>(0.25, 0.88, 1.0) * rim * 0.45;
  let mapped = col / (col + vec3<f32>(1.0));
  return vec4<f32>(pow(mapped, vec3<f32>(1.0 / 2.2)), 1.0);
}
